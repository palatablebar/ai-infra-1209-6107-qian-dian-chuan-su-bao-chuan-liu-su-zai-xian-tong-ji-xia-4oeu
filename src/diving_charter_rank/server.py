"""Pure stdlib HTTP JSON API server and testable in-process dispatch application."""

from __future__ import annotations

import argparse
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from diving_charter_rank.charter_feature_norm import CharterFeatureNormService
from diving_charter_rank.core.charter_wal_db import (
    CharterStorageError,
    CharterWalDatabase,
    OptimisticLockError,
)
from diving_charter_rank.dive_fine_scorer import DiveFineScorerService
from diving_charter_rank.diver_pref_parser import DiverPrefParserService
from diving_charter_rank.reef_diversity_mmr import ReefDiversityMmrService
from diving_charter_rank.season_policy_store import SeasonPolicyStoreService
from diving_charter_rank.tide_urgency_guard import TideUrgencyGuardService
from diving_charter_rank.voyage_rank_receipt import VoyageRankReceiptService

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY_FILE = PROJECT_ROOT / "configs" / "charter_ranking_policy.json"

REGISTERED_ROUTES: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Service liveness, policy version, and storage state"},
    {"method": "GET", "path": "/routes", "summary": "List available JSON API endpoints"},
    {"method": "POST", "path": "/api/charters/rank", "summary": "Rank liveaboard charters with diversity and tide guard"},
    {"method": "POST", "path": "/api/season/publish", "summary": "Publish a new seasonal closure & quota policy version"},
    {"method": "POST", "path": "/api/season/rollback", "summary": "Rollback seasonal policy to a prior version"},
    {"method": "GET", "path": "/api/voyage/receipts", "summary": "Inspect recent persisted voyage ranking receipts"},
]


class CharterRankApp:
    """In-process application wiring all 7 domain modules and pure HTTP dispatch."""

    def __init__(
        self,
        db_path: str | Path,
        receipt_dir: str | Path | None = None,
        seed_policy_path: str | Path | None = None,
    ) -> None:
        self.db = CharterWalDatabase(db_path)
        default_receipt_dir = (
            Path(receipt_dir)
            if receipt_dir is not None
            else self.db.active_path.parent / "receipts"
        )
        policy_seed = seed_policy_path if seed_policy_path is not None else DEFAULT_POLICY_FILE
        self.pref_service = DiverPrefParserService()
        self.norm_service = CharterFeatureNormService()
        self.policy_service = SeasonPolicyStoreService(self.db, seed_policy_path=policy_seed)
        self.scorer_service = DiveFineScorerService()
        self.diversity_service = ReefDiversityMmrService()
        self.tide_service = TideUrgencyGuardService()
        self.receipt_service = VoyageRankReceiptService(self.db, receipt_dir=default_receipt_dir)

        # Wire cross-module policy_hash cache invalidation listeners
        self.policy_service.register_invalidation_listener(
            "dive_fine_scorer", self.scorer_service.invalidate_policy
        )
        self.policy_service.register_invalidation_listener(
            "reef_diversity_mmr", self.diversity_service.invalidate_policy
        )
        self.policy_service.register_invalidation_listener(
            "tide_urgency_guard", self.tide_service.invalidate_policy
        )
        self.policy_service.register_invalidation_listener(
            "voyage_rank_receipt", self.receipt_service.invalidate_policy
        )

    def rank_charters(
        self,
        raw_request: dict[str, Any],
        raw_candidates: list[dict[str, Any]],
        top_k: int = 6,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Execute full 7-module pipeline from raw diver request + candidates to receipt."""
        policy = self.policy_service.active_policy()
        profile = self.pref_service.parse_request(raw_request)
        norm_batch = self.norm_service.normalize_candidates(raw_candidates)
        fine_result = self.scorer_service.score_candidates(
            profile=profile,
            vectors=norm_batch.vectors,
            policy=policy,
            use_cache=use_cache,
        )
        tide_result = self.tide_service.evaluate_candidates(
            candidates=fine_result.eligible_candidates,
            policy=policy,
            now_iso=profile.now_iso,
            party_size=profile.party_size,
            use_cache=use_cache,
        )
        tide_adjusted = [v.as_updated_candidate() for v in tide_result.approved_voyages]
        diversity_result = self.diversity_service.rerank(
            candidates=tide_adjusted,
            policy=policy,
            top_k=max(1, int(top_k)),
            use_cache=use_cache,
        )
        fallback_notes: list[str] = []
        if norm_batch.total_imputed_values > 0:
            fallback_notes.append(
                f"Imputed {norm_batch.total_imputed_values} missing/non-finite numeric feature values via Welford means"
            )
        if norm_batch.zero_variance_columns:
            fallback_notes.append(
                f"Zero-variance columns handled safely: {', '.join(norm_batch.zero_variance_columns)}"
            )
        receipt = self.receipt_service.issue_receipt(
            profile=profile,
            policy=policy,
            fine_result=fine_result,
            tide_result=tide_result,
            diversity_result=diversity_result,
            extra_fallback_notes=fallback_notes,
            use_cache=use_cache,
        )
        payload = receipt.to_dict()
        payload["feature_summary"] = norm_batch.to_dict()
        payload["stage_cache"] = {
            "dive_fine_scorer": fine_result.cache_hit,
            "tide_urgency_guard": tide_result.cache_hit,
            "reef_diversity_mmr": diversity_result.cache_hit,
            "voyage_rank_receipt": receipt.cache_hit,
        }
        return payload

    def publish_season(
        self,
        policy_data: dict[str, Any],
        expected_version: int,
        notes: str | None = None,
    ) -> dict[str, Any]:
        report = self.policy_service.publish(
            policy_data=policy_data,
            expected_version=expected_version,
            notes=notes,
        )
        return report.to_dict()

    def rollback_season(
        self,
        target_version: int,
        expected_version: int,
        reason: str = "Operator rollback via API",
    ) -> dict[str, Any]:
        report = self.policy_service.rollback(
            target_version=target_version,
            expected_version=expected_version,
            reason=reason,
        )
        return report.to_dict()

    def inspect_receipts(self, limit: int = 10) -> dict[str, Any]:
        rows = self.receipt_service.list_recent_receipts(limit=limit)
        return {
            "count": len(rows),
            "policy_version": self.policy_service.active_policy().version_id,
            "policy_hash": self.policy_service.active_policy().policy_hash,
            "receipts": rows,
        }

    def health_status(self) -> dict[str, Any]:
        active = self.policy_service.active_policy()
        return {
            "status": "ok",
            "service": "diving-charter-rank",
            "active_version": active.version_id,
            "policy_hash": active.policy_hash,
            "degraded_storage": self.policy_service.degraded_storage,
            "storage_fallback_reason": self.policy_service.storage_fallback_reason,
            "listeners": list(self.policy_service.registered_listeners()),
            "cache_stats": {
                "dive_fine_scorer": self.scorer_service.cache_stats(),
                "reef_diversity_mmr": self.diversity_service.cache_stats(),
                "tide_urgency_guard": self.tide_service.cache_stats(),
                "voyage_rank_receipt": self.receipt_service.cache_stats(),
            },
        }

    def dispatch(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Pure testable HTTP router returning (status_code, response_dict)."""
        verb = method.upper().strip()
        parsed = urlparse(path)
        route = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        body = payload or {}

        try:
            if verb == "GET" and route == "/healthz":
                return HTTPStatus.OK, self.health_status()

            if verb == "GET" and route == "/routes":
                return HTTPStatus.OK, {"routes": REGISTERED_ROUTES}

            if verb == "GET" and route == "/api/voyage/receipts":
                raw_limit = query.get("limit", ["10"])[0]
                limit = max(1, min(100, int(raw_limit)))
                return HTTPStatus.OK, self.inspect_receipts(limit=limit)

            if verb == "POST" and route == "/api/charters/rank":
                raw_req = body.get("request")
                raw_cands = body.get("candidates")
                if not isinstance(raw_req, dict) or not isinstance(raw_cands, list):
                    return HTTPStatus.BAD_REQUEST, {
                        "error_code": "ERR_INVALID_RANK_PAYLOAD",
                        "message": "Body must include object 'request' and list 'candidates'.",
                    }
                top_k = int(body.get("top_k", 6))
                use_cache = bool(body.get("use_cache", True))
                result = self.rank_charters(
                    raw_request=raw_req,
                    raw_candidates=raw_cands,
                    top_k=top_k,
                    use_cache=use_cache,
                )
                return HTTPStatus.OK, result

            if verb == "POST" and route == "/api/season/publish":
                policy_obj = body.get("policy")
                if not isinstance(policy_obj, dict) or "expected_version" not in body:
                    return HTTPStatus.BAD_REQUEST, {
                        "error_code": "ERR_INVALID_PUBLISH_PAYLOAD",
                        "message": "Body must include object 'policy' and integer 'expected_version'.",
                    }
                result = self.publish_season(
                    policy_data=policy_obj,
                    expected_version=int(body["expected_version"]),
                    notes=body.get("notes"),
                )
                return HTTPStatus.OK, result

            if verb == "POST" and route == "/api/season/rollback":
                if "target_version" not in body or "expected_version" not in body:
                    return HTTPStatus.BAD_REQUEST, {
                        "error_code": "ERR_INVALID_ROLLBACK_PAYLOAD",
                        "message": "Body must include integers 'target_version' and 'expected_version'.",
                    }
                result = self.rollback_season(
                    target_version=int(body["target_version"]),
                    expected_version=int(body["expected_version"]),
                    reason=str(body.get("reason", "Operator rollback via API")),
                )
                return HTTPStatus.OK, result

            return HTTPStatus.NOT_FOUND, {
                "error_code": "ERR_ROUTE_NOT_FOUND",
                "message": f"No handler registered for {verb} {route}",
            }
        except OptimisticLockError as exc:
            return HTTPStatus.CONFLICT, exc.to_dict()
        except CharterStorageError as exc:
            return HTTPStatus.BAD_REQUEST, exc.to_dict()
        except (ValueError, TypeError) as exc:
            return HTTPStatus.BAD_REQUEST, {
                "error_code": "ERR_BAD_REQUEST",
                "message": str(exc),
            }


def create_app(
    db_path: str | Path,
    receipt_dir: str | Path | None = None,
    seed_policy_path: str | Path | None = None,
) -> CharterRankApp:
    """Factory creating an isolated, fully wired CharterRankApp instance."""
    return CharterRankApp(
        db_path=db_path,
        receipt_dir=receipt_dir,
        seed_policy_path=seed_policy_path,
    )


def make_http_handler(app: CharterRankApp) -> type[BaseHTTPRequestHandler]:
    """Bind a BaseHTTPRequestHandler subclass to a CharterRankApp instance."""

    class CharterHttpHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, body: dict[str, Any]) -> None:
            encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status_code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            status, body = app.dispatch("GET", self.path)
            self._send_json(status, body)

        def do_POST(self) -> None:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                content_len = max(0, int(raw_len))
            except ValueError:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error_code": "ERR_INVALID_CONTENT_LENGTH", "message": "Invalid Content-Length"},
                )
                return
            raw_bytes = self.rfile.read(content_len) if content_len > 0 else b"{}"
            try:
                payload = json.loads(raw_bytes.decode("utf-8")) if raw_bytes else {}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error_code": "ERR_INVALID_JSON", "message": str(exc)},
                )
                return
            status, body = app.dispatch("POST", self.path, payload)
            self._send_json(status, body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return CharterHttpHandler


def run_server(
    host: str,
    port: int,
    db_path: str | Path,
    receipt_dir: str | Path | None = None,
    seed_policy_path: str | Path | None = None,
) -> None:
    """Start ThreadingHTTPServer serving diving charter ranking APIs."""
    app = create_app(db_path=db_path, receipt_dir=receipt_dir, seed_policy_path=seed_policy_path)
    server = ThreadingHTTPServer((host, port), make_http_handler(app))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run diving-charter-rank HTTP JSON server.")
    parser.add_argument("--host", default=os.environ.get("CHARTER_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("CHARTER_PORT", "8000")))
    parser.add_argument(
        "--db-path",
        default=os.environ.get("CHARTER_DB_PATH", str(PROJECT_ROOT / "data" / "charter_rank.sqlite3")),
    )
    parser.add_argument(
        "--receipt-dir",
        default=os.environ.get("CHARTER_RECEIPT_DIR", str(PROJECT_ROOT / "data" / "receipts")),
    )
    parser.add_argument(
        "--policy-path",
        default=os.environ.get("CHARTER_POLICY_PATH", str(DEFAULT_POLICY_FILE)),
    )
    args = parser.parse_args(argv)
    run_server(
        host=args.host,
        port=args.port,
        db_path=args.db_path,
        receipt_dir=args.receipt_dir,
        seed_policy_path=args.policy_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
