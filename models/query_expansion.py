"""
WordNet query expansion for relevance feedback.

Instead of captioning what the user marked (a captioning VLM describes
*everything* in a crop -- background, colors, actions -- not the aspect the
user meant to emphasize), this builds a bag of words anchored on the query
itself and lets the retrieval model pick from it:

1. Candidates: for each content word of the query, its WordNet synonyms,
   hyponyms (more specific kinds), hypernyms (more general kinds) and, for
   adjectives, similar adjectives. Each candidate is substituted into the
   query in place of the word it came from ("red car" -> "red sedan"), so a
   term modulates the query instead of pulling toward a different concept.
2. Scoring, in the retriever's own embedding space: a candidate's gain is
   how much better it matches the positive images than the original query
   does, net of how much it matches the negatives:
       gain(t) = [sim(t, pos) - lam * sim(t, neg)] - [sim(q, pos) - lam * sim(q, neg)]
3. Selection: only candidates with gain > 0 AND cos(t, query) >= a minimum
   (the drift guard -- keeps the expansion within the original concept),
   top-k by gain.
4. The kept candidates' text embeddings, weighted by a softmax of their
   gains, average into one vector that compute_feedback_query_vector adds
   to the Rocchio update.

Nothing is generated: every term comes from WordNet and is confirmed by the
same model that searches the index, so the expansion can't introduce
content that isn't related to the query.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from models.vlm_wrapper import VLMWrapperRetrieval

# Small built-in list so this needs only the WordNet corpus, not NLTK's
# stopwords corpus too.
STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "without",
    "and", "or", "but", "by", "from", "into", "onto", "over", "under", "near",
    "is", "are", "was", "were", "be", "being", "been", "it", "its", "this",
    "that", "these", "those", "some", "any", "very", "who", "which", "while",
    "photo", "image", "picture", "frame", "scene", "video",
}

WORD_RE = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*")

_wordnet = None


def _get_wordnet():
    """Lazily loads NLTK's WordNet reader, downloading the corpus on first
    use if it isn't installed yet (the Dockerfile pre-downloads it)."""
    global _wordnet
    if _wordnet is None:
        import nltk
        try:
            nltk.data.find("corpora/wordnet")
        except LookupError:
            nltk.download("wordnet", quiet=True)
        from nltk.corpus import wordnet
        _wordnet = wordnet
    return _wordnet


def _lemma_names(synsets) -> List[str]:
    names = []
    for synset in synsets:
        for lemma in synset.lemmas():
            names.append(lemma.name().replace("_", " ").lower())
    return names


def _synset_frequency(synset) -> int:
    """How often a synset's lemmas occur in WordNet's sense-tagged corpus.
    synset.hyponyms() comes in no useful order ("person" lists "cashier"
    and "arrogator" before "child" or "worker"), so hyponyms are ranked by
    this to keep the common, visually typical ones within the cap."""
    return sum(lemma.count() for lemma in synset.lemmas())


def _noun_adj_synsets(key: str, max_senses: Optional[int] = None) -> list:
    """A word's noun and adjective senses, most frequent first per part of
    speech. Verbs are left out on purpose: substituting verb lemmas
    ("riding" -> "prance", "go") produced mostly ungrammatical noise."""
    wn = _get_wordnet()
    synsets = []
    for pos in (wn.NOUN, wn.ADJ, wn.ADJ_SAT):
        synsets += wn.synsets(key, pos=pos)[:max_senses]
    return synsets


def _query_spans(query: str) -> List[Tuple[int, int, str]]:
    """Content-word spans of the query, as (start, end, wordnet_key).
    Two-word compounds WordNet knows ("traffic light") are kept as one span
    so they're expanded as a unit instead of word by word."""
    wn = _get_wordnet()
    words = [(m.start(), m.end(), m.group().lower()) for m in WORD_RE.finditer(query)]
    spans = []
    i = 0
    while i < len(words):
        if i + 1 < len(words):
            compound = f"{words[i][2]}_{words[i + 1][2]}"
            if _noun_adj_synsets(compound):
                spans.append((words[i][0], words[i + 1][1], compound))
                i += 2
                continue
        start, end, word = words[i]
        if word not in STOPWORDS and len(word) > 2 and _noun_adj_synsets(word):
            spans.append((start, end, word))
        i += 1
    return spans


def wordnet_candidates(
    query: str,
    max_senses: int = 1,
    max_hyponyms_per_sense: int = 25,
    max_candidates_per_word: int = 60,
) -> List[Dict[str, str]]:
    """
    WordNet expansion candidates for every content word of `query`, each as
    {term, source, relation, text}: `text` is the query with `source`
    replaced by `term`. Only a word's first `max_senses` noun/adjective
    senses are used -- WordNet orders senses by frequency, and the rare
    ones ("road" as "a way or means" -> "agency", "red" as a communist ->
    "bolshie") are mostly noise for visual search.
    """
    wn = _get_wordnet()
    candidates: List[Dict[str, str]] = []
    seen_texts = set()

    for start, end, key in _query_spans(query):
        source = key.replace("_", " ")
        per_word: List[Tuple[str, str]] = []
        for synset in _noun_adj_synsets(key, max_senses):
            per_word += [(name, "synonym") for name in _lemma_names([synset])]
            # Hyponyms that are kinds of person are skipped: WordNet files
            # roles, ethnicities, religions and outright slurs side by side
            # under noun.person, with no flag to tell them apart -- and
            # they're mostly social categories, not something a frame shows.
            # (Checked per hyponym: person.n.01 itself sits in noun.Tops.)
            hyponyms = [h for h in synset.hyponyms() if h.lexname() != "noun.person"]
            hyponyms = sorted(hyponyms, key=_synset_frequency, reverse=True)
            per_word += [(name, "hyponym") for name in _lemma_names(hyponyms[:max_hyponyms_per_sense])]
            per_word += [(name, "hypernym") for name in _lemma_names(synset.hypernyms())]
            if synset.pos() in ("a", "s"):
                per_word += [(name, "similar") for name in _lemma_names(synset.similar_tos())]

        kept = 0
        for term, relation in per_word:
            if kept >= max_candidates_per_word:
                break
            if term == source or any(ch.isdigit() or ch == "." for ch in term):
                continue
            text = f"{query[:start]}{term}{query[end:]}"
            if text in seen_texts:
                continue
            seen_texts.add(text)
            candidates.append({"term": term, "source": source, "relation": relation, "text": text})
            kept += 1
    return candidates


def _embed_texts(wrapper: VLMWrapperRetrieval, texts: List[str], batch_size: int = 64) -> torch.Tensor:
    chunks = []
    for i in range(0, len(texts), batch_size):
        inputs = wrapper.process_inputs(text=texts[i:i + batch_size])
        with torch.no_grad():
            chunks.append(wrapper.get_text_embeddings(inputs))
    return F.normalize(torch.cat(chunks, dim=0), p=2, dim=-1)


def expand_query(
    wrapper: VLMWrapperRetrieval,
    query: str,
    query_embeds: torch.Tensor,
    positive_image_embeds: torch.Tensor,
    negative_image_embeds: Optional[torch.Tensor] = None,
    top_k: int = 8,
    min_query_similarity: float = 0.85,
    negative_weight: float = 0.5,
    temperature: float = 0.01,
) -> Tuple[Optional[torch.Tensor], List[Dict[str, Any]]]:
    """
    Picks WordNet expansions of `query` that the positive images confirm
    (see the module docstring) and returns (vector, terms):
      - vector: (dim,) L2-normalized weighted mean of the kept candidates'
        text embeddings, or None if no candidate beat the query itself.
      - terms: the kept candidates, best first, each with its gain,
        query similarity and softmax weight -- what Explain shows.

    query_embeds is the (1, dim) normalized query embedding; the image
    embeds are (N, dim), normalized, one row per image/crop.
    min_query_similarity is a text-text cosine: CLIP puts single-word
    substitutions of the same query in a high ~0.75-0.99 band, so the
    drift guard has to sit high in it to mean anything.
    temperature is in cosine units: CLIP image-text similarities sit in a
    narrow ~0.2-0.35 band, so gains are hundredths, and 0.01 keeps the
    softmax from collapsing to uniform.
    """
    candidates = wordnet_candidates(query)
    if not candidates or positive_image_embeds is None or len(positive_image_embeds) == 0:
        return None, []

    device = query_embeds.device
    texts = _embed_texts(wrapper, [c["text"] for c in candidates]).to(device)
    query_vec = query_embeds.reshape(-1)
    positives = positive_image_embeds.to(device)

    def contrast(vectors: torch.Tensor) -> torch.Tensor:
        score = (vectors @ positives.T).mean(dim=-1)
        if negative_image_embeds is not None and len(negative_image_embeds) > 0:
            score = score - negative_weight * (vectors @ negative_image_embeds.to(device).T).mean(dim=-1)
        return score

    baseline = contrast(query_vec.unsqueeze(0))[0]
    gains = contrast(texts) - baseline
    query_sims = texts @ query_vec

    eligible = ((gains > 0) & (query_sims >= min_query_similarity)).nonzero(as_tuple=True)[0]
    if len(eligible) == 0:
        return None, []
    order = eligible[torch.argsort(gains[eligible], descending=True)][:top_k]

    weights = torch.softmax(gains[order] / temperature, dim=0)
    vector = F.normalize((weights.unsqueeze(-1) * texts[order]).sum(dim=0), p=2, dim=-1)

    terms = [
        {
            **candidates[idx],
            "gain": round(float(gains[idx]), 4),
            "query_similarity": round(float(query_sims[idx]), 4),
            "weight": round(float(weight), 4),
        }
        for idx, weight in zip(order.tolist(), weights.tolist())
    ]
    return vector, terms


# ---------------------------------------------------------------------------
# Caption highlighting (Explain UI)
# ---------------------------------------------------------------------------
# The expansion above keeps at most top_k terms, and those tend to be rare
# lemmas ("motorcar", "cerise") that a captioning model never writes -- it
# says "car", "vehicle", "red". So the caption highlighter matches against
# the query's whole WordNet neighbourhood (the query words themselves plus
# every candidate relative), lemmatized with morphy so "sedans", "rides" or
# "bikes" still hit, and marks which matches were actually kept by the
# expansion (with their weight).

_RELATION_PRIORITY = {"query": 0, "kept": 1, "synonym": 2, "similar": 3, "hyponym": 4, "hypernym": 5}


def _norm_phrase(text: str) -> str:
    return " ".join(re.split(r"[\s_-]+", text.lower().strip()))


def _base_forms(word: str, verbs: bool = True) -> set:
    """`word` plus its WordNet base forms as noun and adjective (and verb,
    unless verbs=False)."""
    wn = _get_wordnet()
    forms = {word}
    for pos in (wn.NOUN, wn.ADJ, wn.VERB) if verbs else (wn.NOUN, wn.ADJ):
        base = wn.morphy(word, pos)
        if base:
            forms.add(base.replace("_", " "))
    return forms


def caption_lexicon(
    query: str,
    kept_terms: Optional[List[Dict[str, Any]]] = None,
    max_senses: int = 2,
) -> Dict[str, Dict[str, Any]]:
    """
    phrase (normalized, base form) -> {term, source, relation, kept, weight}
    for highlighting captions. relation is "query" for the query's own
    content words, otherwise the WordNet relation to the query word it came
    from. Entries in kept_terms (expand_query's output) are flagged
    kept=True with their weight.
    """
    lexicon: Dict[str, Dict[str, Any]] = {}

    def add(key: str, entry: Dict[str, Any]) -> None:
        key = _norm_phrase(key)
        if not key or key in STOPWORDS:
            return
        current = lexicon.get(key)
        if current is None or _RELATION_PRIORITY[entry["relation"]] < _RELATION_PRIORITY[current["relation"]]:
            lexicon[key] = entry

    for match in WORD_RE.finditer(query):
        word = match.group().lower()
        if word in STOPWORDS or len(word) <= 2:
            continue
        for form in _base_forms(word):
            add(form, {"term": word, "source": word, "relation": "query", "kept": False, "weight": None})

    for cand in wordnet_candidates(query, max_senses=max_senses, max_hyponyms_per_sense=60,
                                   max_candidates_per_word=400):
        add(cand["term"], {"term": cand["term"], "source": cand["source"], "relation": cand["relation"],
                           "kept": False, "weight": None})

    for kept in kept_terms or []:
        term = str(kept.get("term", ""))
        add(term, {"term": term, "source": kept.get("source", ""),
                   "relation": "kept", "wordnet_relation": kept.get("relation"),
                   "kept": True, "weight": kept.get("weight")})
    return lexicon


def caption_highlights(text: str, lexicon: Dict[str, Dict[str, Any]], max_ngram: int = 3) -> List[Dict[str, Any]]:
    """
    Non-overlapping spans of `text` that match `lexicon`, longest phrase
    first: [{start, end, term, source, relation, kept, weight}], offsets in
    characters of `text`. The last word of a phrase is lemmatized, so
    plurals and inflected verbs match their base form.
    """
    if not text or not lexicon:
        return []
    tokens = [(m.start(), m.end(), m.group().lower()) for m in WORD_RE.finditer(text)]
    spans = []
    i = 0
    while i < len(tokens):
        hit = None
        for n in range(min(max_ngram, len(tokens) - i), 0, -1):
            words = [t[2] for t in tokens[i:i + n]]
            if n == 1 and words[0] in STOPWORDS:
                break
            prefix = " ".join(words[:-1])
            nominal = _base_forms(words[-1], verbs=False)
            for last in _base_forms(words[-1]):
                key = _norm_phrase(f"{prefix} {last}" if prefix else last)
                entry = lexicon.get(key)
                # Verb lemmatization ("rides" -> "ride") only for the query's
                # own words: WordNet relatives are nouns/adjectives, and
                # "driving" -> "drive" (a kind of road) is a false hit.
                if entry and (last in nominal or entry["relation"] == "query"):
                    hit = (n, entry)
                    break
            if hit:
                break
        if hit:
            n, entry = hit
            spans.append({"start": tokens[i][0], "end": tokens[i + n - 1][1], **entry})
            i += n
        else:
            i += 1
    return spans
