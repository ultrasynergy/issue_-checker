from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import settings


@dataclass
class ReferenceIssue:
    number: int
    text: str
    verdict: str
    duplicate_of_issue_number: int | None
    title: str


class IssueClassifierEngine:
    def __init__(self) -> None:
        self.reference_issues: list[ReferenceIssue] = []

        self.embedding_model_name = "sentence-transformers/all-MiniLM-L6-v2"
        self._embedder = None
        self._openai_client = None
        self._deep_backend = "none"
        self._embeddings = None
        self._deep_error: str | None = None

        # Fallback baseline if deep model is unavailable in runtime environment.
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words="english")
        self._X = None
        self.model_version = "hybrid-tfidf-v1"

        if settings.openai_api_key.strip():
            try:
                from openai import OpenAI

                self.embedding_model_name = settings.openai_embedding_model
                self._openai_client = OpenAI(api_key=settings.openai_api_key)
                self._deep_backend = "openai"
                self.model_version = f"hybrid-openai-{self.embedding_model_name}-tfidf-v1"
            except Exception as exc:
                self._openai_client = None
                self._deep_error = f"OpenAI deep model unavailable ({exc})."

        if self._openai_client is None:
            # Defer SentenceTransformer load so app startup (and port bind) is not blocked.
            self._embedder = None
            self._deep_backend = "none"
            self.model_version = "tfidf-only-v1"
            self._deep_error = None  # Set when load is attempted

    def _ensure_embedder(self) -> None:
        """Load SentenceTransformer once on first use (e.g. in background index build)."""
        if self._openai_client is not None or self._embedder is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.embedding_model_name, local_files_only=True)
            self._deep_backend = "sbert"
            self.model_version = "hybrid-sbert-tfidf-v1"
            self._deep_error = None
        except Exception as e:
            self._embedder = None
            self._deep_error = f"Deep model unavailable ({e})."
            self.model_version = "tfidf-only-v1"

    def _encode_openai(self, texts: list[str]) -> np.ndarray:
        if self._openai_client is None:
            raise RuntimeError("OpenAI client not initialized.")
        vectors: list[list[float]] = []
        batch_size = 64
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            response = self._openai_client.embeddings.create(model=self.embedding_model_name, input=batch)
            vectors.extend(item.embedding for item in response.data)
        arr = np.array(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
        return arr / norms

    def rebuild_index(self, reference_issues: list[ReferenceIssue]) -> None:
        self.reference_issues = reference_issues
        corpus = [r.text for r in reference_issues]
        if not corpus:
            self._embeddings = None
            self._X = None
            return
        self._X = self.vectorizer.fit_transform(corpus)
        if self._openai_client is not None:
            try:
                self._embeddings = self._encode_openai(corpus)
                return
            except Exception as exc:
                self._embeddings = None
                self._deep_error = f"OpenAI embedding failed ({exc})."
        self._ensure_embedder()
        if self._embedder is not None:
            self._embeddings = self._embedder.encode(corpus, normalize_embeddings=True)
            return
        self._embeddings = None

    def predict(self, new_issue_text: str) -> dict:
        result = self.predict_both(new_issue_text)
        return result["combined"]

    def predict_both(self, new_issue_text: str) -> dict:
        if not self.reference_issues or (self._embeddings is None and self._X is None):
            unknown = {
                "verdict": "unknown",
                "confidence": 0.0,
                "explanation": "No historical labeled issues available yet.",
                "duplicate_of_issue_number": None,
                "top_matches": [],
                "suggestions": ["Run sync to ingest and label repository issues first."],
                "model_version": "n/a",
            }
            return {"combined": unknown, "deep_learning": unknown, "tfidf": unknown}

        deep_result = self._predict_deep(new_issue_text)
        tfidf_result = self._predict_tfidf(new_issue_text)
        combined = self._combine_predictions(deep_result, tfidf_result)
        return {"combined": combined, "deep_learning": deep_result, "tfidf": tfidf_result}

    def _predict_deep(self, new_issue_text: str) -> dict:
        if self._embeddings is None:
            return {
                "verdict": "unknown",
                "confidence": 0.0,
                "explanation": self._deep_error or "Deep model unavailable in current runtime; using TF-IDF fallback.",
                "duplicate_of_issue_number": None,
                "top_matches": [],
                "suggestions": ["Check TF-IDF output below."],
                "model_version": "sbert-unavailable",
            }
        if self._deep_backend == "openai" and self._openai_client is not None:
            q_vec = self._encode_openai([new_issue_text])[0]
            sims = np.dot(self._embeddings, q_vec)
            return self._predict_from_similarities(sims, f"openai-{self.embedding_model_name}")
        if self._deep_backend == "sbert" and self._embedder is not None:
            q_vec = self._embedder.encode([new_issue_text], normalize_embeddings=True)[0]
            sims = np.dot(self._embeddings, q_vec)
            return self._predict_from_similarities(sims, "sbert-all-MiniLM-L6-v2")
        return {
            "verdict": "unknown",
            "confidence": 0.0,
            "explanation": self._deep_error or "Deep model unavailable in current runtime; using TF-IDF fallback.",
            "duplicate_of_issue_number": None,
            "top_matches": [],
            "suggestions": ["Check TF-IDF output below."],
            "model_version": "deep-unavailable",
        }

    def _predict_tfidf(self, new_issue_text: str) -> dict:
        if self._X is None:
            return {
                "verdict": "unknown",
                "confidence": 0.0,
                "explanation": "TF-IDF index not built yet.",
                "duplicate_of_issue_number": None,
                "top_matches": [],
                "suggestions": ["Rebuild index and retry."],
                "model_version": "tfidf-v1",
            }
        q = self.vectorizer.transform([new_issue_text])
        sims = cosine_similarity(q, self._X)[0]
        return self._predict_from_similarities(sims, "tfidf-v1")

    def _combine_predictions(self, deep_result: dict, tfidf_result: dict) -> dict:
        if deep_result["verdict"] != "unknown":
            combined = deep_result.copy()
            if tfidf_result["verdict"] == deep_result["verdict"]:
                combined["explanation"] = (
                    f"{deep_result['explanation']} TF-IDF agrees with the same verdict."
                )
            else:
                combined["explanation"] = (
                    f"{deep_result['explanation']} TF-IDF suggests '{tfidf_result['verdict']}'."
                )
            combined["model_version"] = "hybrid-sbert-primary-v1"
            return combined
        combined = tfidf_result.copy()
        combined["model_version"] = "hybrid-tfidf-fallback-v1"
        return combined

    def _predict_from_similarities(self, sims: np.ndarray, model_version: str) -> dict:
        
        rank = sims.argsort()[::-1][:5]

        top_matches = []
        weighted = {"duplicate": 0.0, "invalid": 0.0, "valid": 0.0}

        for idx in rank:
            ref = self.reference_issues[idx]
            score = float(sims[idx])
            top_matches.append(
                {
                    "issue_number": ref.number,
                    "title": ref.title,
                    "verdict": ref.verdict,
                    "duplicate_of_issue_number": ref.duplicate_of_issue_number,
                    "similarity": round(score, 4),
                }
            )
            if ref.verdict in weighted:
                weighted[ref.verdict] += score

        verdict = max(weighted, key=weighted.get)
        total = sum(weighted.values()) + 1e-9
        confidence = weighted[verdict] / total

        duplicate_of_issue_number = None
        if verdict == "duplicate":
            for m in top_matches:
                if m["verdict"] == "duplicate":
                    duplicate_of_issue_number = m.get("duplicate_of_issue_number") or m.get("issue_number")
                    break

        explanation = self._build_explanation(verdict, confidence, top_matches)
        suggestions = self._build_suggestions(verdict, top_matches, duplicate_of_issue_number)

        return {
            "verdict": verdict,
            "confidence": round(float(confidence), 4),
            "explanation": explanation,
            "duplicate_of_issue_number": duplicate_of_issue_number,
            "top_matches": top_matches,
            "suggestions": suggestions,
            "model_version": model_version,
        }

    def _build_explanation(self, verdict: str, confidence: float, top_matches: list[dict]) -> str:
        if not top_matches:
            return "No similar historical issue was found."
        head = top_matches[0]
        return (
            f"Predicted '{verdict}' with confidence {confidence:.2f}. "
            f"Closest historical issue is #{head['issue_number']} ({head['title']}) "
            f"with similarity {head['similarity']:.2f}."
        )

    def _build_suggestions(self, verdict: str, top_matches: list[dict], duplicate_ref: int | None) -> list[str]:
        if verdict == "duplicate":
            target = duplicate_ref or (top_matches[0]["issue_number"] if top_matches else None)
            return [
                f"Review and reference existing issue #{target} before opening a new report." if target else "Check closest existing issue before filing.",
                "Add reproduction differences if your case is not exactly the same.",
            ]

        if verdict == "invalid":
            return [
                "Include clear reproduction steps with expected vs actual behavior.",
                "Attach logs/screenshots and environment details to make the report actionable.",
            ]

        if verdict == "valid":
            return ["Issue appears actionable; include minimal reproduction and logs for faster triage."]

        return ["Insufficient confidence; manually review similar issues."]
