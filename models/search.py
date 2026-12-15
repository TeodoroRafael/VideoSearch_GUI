import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image
# torch must be imported before faiss: on macOS, loading faiss's bundled
# OpenMP runtime first corrupts torch's own thread pool init and segfaults
# on the first model forward pass (see write_faiss_index.py). That import
# order isn't enough on its own here though: index.search() (unlike the
# add()-only path write_faiss_index.py uses) spins up faiss's own OpenMP
# thread pool, which segfaults if a torch forward pass already ran in this
# process — so pin faiss to single-threaded search too.
import torch
import torch.nn.functional as F
import faiss
faiss.omp_set_num_threads(1)

from models.annotation import get_annotation
from models.configs import load_vlm_wrapper
from models.frame_extractor import frames_dir_for_video, get_video_fps
from models.segmentation import build_selected_segments_image
from models.query_expansion import expand_query
from models.relevance_feedback import (
    CaptionVLMRelevanceFeedback,
    ImageEmbeddingRelevanceFeedback,
    crop_annotation_boxes,
    whole_image_box,
)
from models.write_faiss_index import faiss_index_path

FRAME_IDX_RE = re.compile(r"(\d+)")


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def id_map_path(video_path: str, video_name: str) -> str:
    video_dir = os.path.dirname(os.path.abspath(video_path))
    return os.path.join(video_dir, f"{video_name}_id_map.json")


def load_id_map(video_path: str, video_name: str) -> Dict[int, Dict[str, str]]:
    with open(id_map_path(video_path, video_name), "r") as f:
        entries = json.load(f)
    return {entry["faiss_id"]: entry for entry in entries}


def frame_idx_from_label(label: str) -> Optional[int]:
    match = FRAME_IDX_RE.search(label)
    return int(match.group(1)) if match else None


def embed_query(
    query: str,
    model_family: str = "clip",
    model_id: Optional[str] = None,
    device: Optional[str] = None,
) -> np.ndarray:
    """
    Encode `query` with the same VLM family used to build the FAISS index,
    L2-normalized so its inner product with the (also normalized) index
    vectors is cosine similarity.
    """
    if device is None:
        device = get_device()

    # Cached across requests — see load_vlm_wrapper() — so repeated searches
    # don't pay from_pretrained()'s cost (a few seconds) every time.
    wrapper = load_vlm_wrapper(model_family, model_id, device)

    inputs = wrapper.process_inputs(text=[query])
    with torch.no_grad():
        embeds = wrapper.get_text_embeddings(inputs)

    vector = embeds.cpu().numpy().astype("float32")
    faiss.normalize_L2(vector)
    return vector


def frame_path_for_label(video_path: str, label: str) -> str:
    return os.path.join(frames_dir_for_video(video_path), label)


def prepare_annotation(
    video_path: str, label: str, annotation: Optional[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    """
    Resolves one frame's (normalized -- models/annotation.py) annotation
    into what the feedback/explain code actually feeds a model:
      - "boxes": unchanged -- crops come straight from the frame;
      - "segments": writes the frame with every unselected pixel erased
        (models/segmentation.py's build_selected_segments_image) and adds
        selected_path (that image) and bbox (the selection's bounding box,
        same {x, y, width, height} fraction format as a drawn box).
    Returns None when there's nothing usable (no annotation, or segment ids
    that no longer match a label map) -- callers then fall back to the
    whole frame, same as an unannotated one.
    """
    if not annotation:
        return None
    if annotation["mode"] == "boxes":
        return annotation if annotation["boxes"] else None

    selected_path, bbox = build_selected_segments_image(
        video_path, label, frame_path_for_label(video_path, label), annotation["segment_ids"]
    )
    if selected_path is None:
        return None
    return {**annotation, "selected_path": selected_path, "bbox": bbox}


def annotation_crops(video_path: str, label: str, annotation: Dict[str, Any]) -> List[Image.Image]:
    """
    The image(s) a prepared annotation contributes as feedback samples:
    one crop per drawn box, or, for segments, a single crop of the
    selection's bounding box out of the erased-background image -- all the
    selected segments of a frame together form one sample (they're usually
    parts of the same thing -- a shirt, a cap, a pair of jeans). Cropping
    to the selection, rather than embedding the full erased frame, keeps a
    small object from shrinking to a few pixels (or being cut off by the
    retrieval model's center crop) once the image is resized for it.
    """
    if annotation["mode"] == "segments":
        selected_image = Image.open(annotation["selected_path"]).convert("RGB")
        return crop_annotation_boxes(selected_image, [annotation["bbox"]])
    frame_image = Image.open(frame_path_for_label(video_path, label)).convert("RGB")
    return crop_annotation_boxes(frame_image, annotation["boxes"])


def _search_index(
    video_path: str,
    video_name: str,
    query_vector: np.ndarray,
    k: int,
) -> List[Dict[str, Any]]:
    """Search `<video_name>.faiss` with an already-embedded, L2-normalized
    `query_vector` for the `k` most similar shot-boundary frames. Returns
    each match's frame path, frame index, playback time (seconds) and
    cosine-similarity score, ranked best first."""
    index = faiss.read_index(faiss_index_path(video_path, video_name))
    id_map = load_id_map(video_path, video_name)

    k = min(k, index.ntotal)
    if k == 0:
        return []

    scores, ids = index.search(query_vector, k)

    fps = get_video_fps(video_path)
    frames_dir = frames_dir_for_video(video_path)

    results = []
    for score, faiss_id in zip(scores[0].tolist(), ids[0].tolist()):
        entry = id_map.get(faiss_id)
        if entry is None:
            continue
        label = entry["label"]
        frame_idx = frame_idx_from_label(label)
        time = (frame_idx / fps) if (frame_idx is not None and fps) else None
        results.append({
            "label": label,
            "path": os.path.join(frames_dir, label),
            "frame_idx": frame_idx,
            "time": time,
            "score": score,
        })
    return results


def search_frames(
    video_path: str,
    video_name: str,
    query: str,
    k: int = 10,
    model_family: str = "clip",
    model_id: Optional[str] = None,
    device: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Embed `query` and search `<video_name>.faiss` (built by
    write_faiss_index.build_index_for_frames) for the `k` most similar
    shot-boundary frames. Returns each match's frame path, frame index,
    playback time (seconds) and cosine-similarity score, ranked best first.
    """
    query_vector = embed_query(query, model_family, model_id, device)
    return _search_index(video_path, video_name, query_vector, k)


def compute_feedback_query_vector(
    video_path: str,
    video_name: str,
    query: str,
    positive_labels: List[str],
    negative_labels: List[str],
    annotations_by_label: Optional[Dict[str, Dict[str, Any]]] = None,
    model_family: str = "clip",
    model_id: Optional[str] = None,
    device: Optional[str] = None,
    alpha: float = 0.8,
    beta_specific: float = 0.3,
    beta_generalist: float = 0.2,
    gamma: float = 0.2,
    beta_text: float = 0.2,
    return_expansion: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, List[Dict[str, Any]]]]:
    """
    Computes the updated query embedding for one relevance-feedback round:
        updated = alpha*query + beta_specific*positive_specific
                  + beta_generalist*positive_generalist
                  + beta_text*positive_text - gamma*negative

    positive_text is a WordNet query expansion (models/query_expansion.py):
    synonyms/hyponyms/hypernyms of the query's own words, substituted into
    the query, kept only if they match the annotated positive crops better
    than the query itself does (net of the negatives) and stay close to the
    query. It reinforces the aspect the user marked using words anchored on
    their query, instead of a free-form caption of the crop. It runs only
    when there are annotation crops: a frame merely left unselected doesn't
    say which aspect to emphasize. return_expansion=True also returns the
    kept terms (what Explain shows), as (vector, terms).

    A label annotated via the GUI's annotate tool (POST /api/annotations,
    models/annotation.py) is represented ONLY by that annotation -- its
    whole frame is dropped entirely, replaced by annotation_crops(): one
    crop per bounding box (each its own sample -- multiple boxes on one
    frame contribute multiple samples, not one pooled one), or, for SAM
    segments, one image of just the selected segments with every other
    pixel erased. On the positive side this specific signal is kept as
    its own average, pulled with beta_specific -- a stronger weight than
    beta_generalist, the whole-frame positive average, since an
    annotation marks exactly what the user wants rather than "somewhere
    in this frame". The negative side stays a single pooled average
    (whole frames + annotation crops together, weighted by gamma) --
    unlike positive, it isn't split by specificity.

    annotations_by_label carries already-prepared annotations
    (prepare_annotation) -- server.py's handle_feedback passes them since
    it needs them for its response anyway. When None, they're read from
    the annotations memory file here.

    Returns a (1, dim) float32, L2-normalized vector, ready for
    _search_index / search_with_vector -- split out from
    feedback_search_frames so the GUI's k-slider can resize a feedback
    round's result set (search_with_vector) by resending this same vector,
    without recomputing it from labels/boxes, which clear_annotations may
    have already deleted by then (see server.py's handle_feedback).
    """
    if device is None:
        device = get_device()

    wrapper = load_vlm_wrapper(model_family, model_id, device)

    text_inputs = wrapper.process_inputs(text=[query])
    with torch.no_grad():
        query_embeds = wrapper.get_text_embeddings(text_inputs)
    query_embeds = F.normalize(query_embeds, p=2, dim=-1)

    if annotations_by_label is None:
        annotations_by_label = {
            label: prepared
            for label in positive_labels + negative_labels
            for prepared in [prepare_annotation(video_path, label, get_annotation(video_path, video_name, label))]
            if prepared
        }

    def split_paths_and_crops(labels):
        whole_frame_paths = []
        crops = []
        for label in labels:
            annotation = annotations_by_label.get(label)
            if annotation:
                crops.extend(annotation_crops(video_path, label, annotation))
            else:
                whole_frame_paths.append(frame_path_for_label(video_path, label))
        return whole_frame_paths, crops

    positive_paths, positive_crops = split_paths_and_crops(positive_labels)
    negative_paths, negative_crops = split_paths_and_crops(negative_labels)

    feedback = ImageEmbeddingRelevanceFeedback(vlm_wrapper_retrieval=wrapper)
    positive_generalist_embeds = feedback.embed_average(image_paths=positive_paths)
    positive_crop_embeds = feedback.embed_images(images=positive_crops)
    positive_specific_embeds = positive_crop_embeds.mean(dim=0) if positive_crop_embeds is not None else None
    negative_image_embeds = feedback.embed_images(image_paths=negative_paths, images=negative_crops)
    negative_embeds = negative_image_embeds.mean(dim=0) if negative_image_embeds is not None else None

    positive_text_embeds, expanded_terms = None, []
    if positive_crop_embeds is not None and beta_text > 0:
        positive_text_embeds, expanded_terms = expand_query(
            wrapper, query, query_embeds, positive_crop_embeds, negative_image_embeds
        )

    updated_query_embeds = alpha * query_embeds
    if positive_specific_embeds is not None:
        updated_query_embeds = updated_query_embeds + beta_specific * positive_specific_embeds
    if positive_generalist_embeds is not None:
        updated_query_embeds = updated_query_embeds + beta_generalist * positive_generalist_embeds
    if positive_text_embeds is not None:
        updated_query_embeds = updated_query_embeds + beta_text * positive_text_embeds
    if negative_embeds is not None:
        updated_query_embeds = updated_query_embeds - gamma * negative_embeds
    updated_query_embeds = F.normalize(updated_query_embeds, p=2, dim=-1)

    query_vector = updated_query_embeds.cpu().numpy().astype("float32")
    faiss.normalize_L2(query_vector)
    if return_expansion:
        return query_vector, expanded_terms
    return query_vector


def feedback_search_frames(
    video_path: str,
    video_name: str,
    query: str,
    positive_labels: List[str],
    negative_labels: List[str],
    k: int = 10,
    **kwargs: Any,
) -> List[Dict[str, Any]]:
    """
    Re-run the search after relevance feedback on a previous result set --
    see compute_feedback_query_vector for how the updated query is derived.
    Same return shape as search_frames.
    """
    query_vector = compute_feedback_query_vector(
        video_path, video_name, query, positive_labels, negative_labels, **kwargs
    )
    return _search_index(video_path, video_name, query_vector, k)


def search_with_vector(
    video_path: str,
    video_name: str,
    query_vector: List[float],
    k: int = 10,
) -> List[Dict[str, Any]]:
    """
    Re-searches the FAISS index with an already-computed query vector (e.g.
    from a previous compute_feedback_query_vector call) at a new k --
    lets the GUI's k-slider resize a feedback round's result set without
    recomputing it from labels/boxes.
    """
    vector = np.array([query_vector], dtype="float32")
    faiss.normalize_L2(vector)
    return _search_index(video_path, video_name, vector, k)


# Same lightweight LLaVA variant checkpoints/relevance_feedback_checkpoint.py
# uses, so the "Explain" gallery stays responsive instead of pulling in the
# default 7B captioning model just to describe a handful of images.
EXPLAIN_CAPTIONING_MODEL_ID = "llava-hf/llava-interleave-qwen-0.5b-hf"
EXPLAIN_CAPTION_PROMPT = "Describe the visual content of the image in fewer than 25 words."
EXPLAIN_CAPTION_MAX_WORDS = 25


def _truncate_words(text: str, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]) + "..."


def _boxes_to_annotator_json(
    boxes: Optional[List[Dict[str, float]]], img_size: int
) -> List[Dict[str, Any]]:
    """
    Converts the GUI's saved boxes ({x, y, width, height}, each a fraction
    0-1 of the frame's own size -- models/annotation.py) into
    CaptionVLMRelevanceFeedback's expected annotation format: pixel bounds
    within the img_size x img_size square it resizes every frame to before
    cropping. Fractions scale directly into that space since they're
    resolution-independent. No boxes -> one box covering the whole
    (resized) frame, so an unannotated frame still gets captioned as a
    whole -- same behavior as before boxes existed.
    """
    if not boxes:
        return whole_image_box(img_size, "Relevant")
    return [
        {
            "xmin": round(box["x"] * img_size),
            "ymin": round(box["y"] * img_size),
            "xmax": round((box["x"] + box["width"]) * img_size),
            "ymax": round((box["y"] + box["height"]) * img_size),
            "label": "Relevant",
        }
        for box in boxes
    ]


def _caption_source(
    video_path: str, label: str, annotation: Optional[Dict[str, Any]]
) -> Tuple[str, Optional[List[Dict[str, float]]]]:
    """(image to caption, boxes within it to caption from) for one label:
    the erased-background image cropped to the selection for segments, the
    frame and its drawn boxes for boxes, the whole frame otherwise."""
    if annotation and annotation["mode"] == "segments":
        return annotation["selected_path"], [annotation["bbox"]]
    boxes = annotation["boxes"] if annotation else None
    return frame_path_for_label(video_path, label), boxes


def _explain_labels(
    video_path: str,
    query: str,
    labels: List[str],
    annotations_by_label: Dict[str, Dict[str, Any]],
    feedback: CaptionVLMRelevanceFeedback,
) -> List[Dict[str, Any]]:
    if not labels:
        return []

    sources = [_caption_source(video_path, label, annotations_by_label.get(label)) for label in labels]
    paths = [path for path, _ in sources]
    annotator_json_boxes_list = [
        _boxes_to_annotator_json(boxes, feedback.img_size) for _, boxes in sources
    ]

    # Every box (or whole-frame fallback) is tagged "Relevant" regardless of
    # which group (positive/negative) this call is for -- the group split
    # happens by calling this once per side, not by that label -- so the
    # whole flattened output always lands in relevant_captions.
    result = feedback(
        query=query,
        relevant_image_paths=paths,
        annotator_json_boxes_list=annotator_json_boxes_list,
        prompt=EXPLAIN_CAPTION_PROMPT,
        top_k_feedback=len(paths),
    )
    captions = result["relevant_captions"] or []

    # feedback() emits one caption per annotation, flattened in the same
    # per-image-then-per-box order as annotator_json_boxes_list -- regroup
    # them back per frame, joining a frame's own box captions into one
    # string so the gallery still shows one card per frame.
    entries = []
    caption_idx = 0
    for label, path, boxes in zip(labels, paths, annotator_json_boxes_list):
        frame_captions = captions[caption_idx:caption_idx + len(boxes)]
        caption_idx += len(boxes)
        annotation = annotations_by_label.get(label)
        entries.append({
            "label": label,
            "caption": _truncate_words("; ".join(frame_captions), EXPLAIN_CAPTION_MAX_WORDS),
            "mode": annotation["mode"] if annotation else None,
            # Drawn over the frame in the gallery -- segments need none,
            # their image already shows only what was selected.
            "boxes": annotation["boxes"] if annotation and annotation["mode"] == "boxes" else None,
            "image_path": path,
        })
    return entries


def explain_feedback(
    video_path: str,
    query: str,
    positive_labels: List[str],
    negative_labels: List[str],
    annotations_by_label: Optional[Dict[str, Dict[str, Any]]] = None,
    model_family: str = "clip",
    model_id: Optional[str] = None,
    captioning_model_family: str = "llava",
    captioning_model_id: Optional[str] = EXPLAIN_CAPTIONING_MODEL_ID,
    device: Optional[str] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Captions both sides of a feedback round for the "Explain" UI's image
    gallery -- same CaptionVLMRelevanceFeedback pipeline as
    checkpoints/relevance_feedback_checkpoint.py. Purely explanatory:
    compute_feedback_query_vector itself updates the query from raw image
    embeddings, not these generated captions.

    An annotated label is captioned from ONLY what the user marked -- its
    box crop(s), or its selected SAM segments with every other pixel
    erased -- instead of the whole frame. annotations_by_label holds
    prepared annotations (prepare_annotation) rebuilt from what a feedback
    round's own /api/feedback response carried (server.py's
    handle_explain), since by the time Explain runs the annotations memory
    file has typically already been cleared (clear_annotations).

    The positive side only explains labels that HAVE an annotation -- a
    positive frame without one was kept just by being left unselected,
    which isn't a specific enough signal to caption meaningfully, so it's
    dropped from the gallery entirely rather than falling back to a
    whole-frame caption. The negative side keeps explaining every label
    regardless (whole frame when it has no annotation), since a negative
    selection is itself a deliberate, specific signal on its own.

    Captions are truncated to EXPLAIN_CAPTION_MAX_WORDS words: the prompt
    already asks for "fewer than 25 words", but this small, fast captioning
    model doesn't reliably honor that on its own.
    """
    annotations_by_label = annotations_by_label or {}
    positive_labels = [label for label in positive_labels if annotations_by_label.get(label)]

    if not positive_labels and not negative_labels:
        return {"positive": [], "negative": []}

    if device is None:
        device = get_device()

    retrieval_wrapper = load_vlm_wrapper(model_family, model_id, device)
    captioning_wrapper = load_vlm_wrapper(captioning_model_family, captioning_model_id, device)

    feedback = CaptionVLMRelevanceFeedback(
        vlm_wrapper_retrieval=retrieval_wrapper,
        vlm_wrapper_captioning=captioning_wrapper,
    )

    return {
        "positive": _explain_labels(video_path, query, positive_labels, annotations_by_label, feedback),
        "negative": _explain_labels(video_path, query, negative_labels, annotations_by_label, feedback),
    }
