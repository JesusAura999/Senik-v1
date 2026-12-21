#!/usr/bin/env python3
"""Senik's Eyes — Always-On Cactus Mirage Vision Watcher, 2-Person Local Identity Gate & KNOX Presence Tracker."""
from __future__ import annotations

import json
import math
import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

MULTI_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = MULTI_DIR.parent
STATE_DIR = MULTI_DIR / "morph_harness" / "state"
DEFAULT_KNOWN_FACES_DIR = STATE_DIR / "known_faces"
DEFAULT_SNAPSHOT_DIR = STATE_DIR / "eyes_snapshots"
DEFAULT_PRESENCE_JSON = STATE_DIR / "knox_presence.json"
DEFAULT_PRESENCE_LOG = STATE_DIR / "knox_presence_log.jsonl"
BRIDGE_CMD_FILE = ROOT_DIR / "SeniksPygameFace" / "bridge_command.txt"

ALLOWED_PEOPLE = ("Nikolas", "Nacariah")
_PERSON_LABELS = {"person", "man", "woman", "boy", "girl", "human", "people", "face"}


def _cosine_vec(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return (dot / (na * nb)) if (na > 0 and nb > 0) else 0.0


def _image_to_local_embedding(img_path: Path) -> Optional[List[float]]:
    """Compute a 100% local normalized HSV + spatial appearance histogram (zero cloud upload)."""
    try:
        import cv2
        import numpy as np
        raw = np.fromfile(str(img_path), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR) if len(raw) else None
        if img is None:
            return None
        roi = img
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            if cascade_path.is_file():
                clf = cv2.CascadeClassifier(str(cascade_path))
                faces = clf.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(48, 48))
                if len(faces) > 0:
                    x, y, w, h = max(faces, key=lambda r: int(r[2]) * int(r[3]))
                    if w > 0 and h > 0:
                        roi = img[int(y):int(y) + int(h), int(x):int(x) + int(w)]
        except Exception:
            roi = img
        hsv = cv2.cvtColor(cv2.resize(roi, (128, 128)), cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
        norm = float(math.sqrt(sum(float(v) * float(v) for v in hist))) or 1.0
        return [float(v) / norm for v in hist]
    except Exception:
        return None


class LocalTwoPersonIdentityGate:
    """Strictly recognizes ONLY Nikolas or Nacariah locally; anyone else maps to 'unknown'."""

    def __init__(
        self,
        known_faces_dir: Optional[Path] = None,
        *,
        match_threshold: float = 0.78,
        embed_fn: Optional[Callable[[Path], Optional[List[float]]]] = None,
    ) -> None:
        self.known_faces_dir = Path(known_faces_dir) if known_faces_dir else DEFAULT_KNOWN_FACES_DIR
        self.match_threshold = float(match_threshold)
        self._embed_fn = embed_fn or _image_to_local_embedding
        self._refs: Dict[str, List[List[float]]] = {"Nikolas": [], "Nacariah": []}
        self.reload_references()

    def reload_references(self) -> None:
        self._refs = {"Nikolas": [], "Nacariah": []}
        for canonical, aliases in (("Nikolas", ("nikolas", "nik")), ("Nacariah", ("nacariah", "cari"))):
            for alias in aliases:
                d = self.known_faces_dir / alias
                if not d.is_dir():
                    continue
                for img_p in sorted(d.glob("*.*")):
                    if img_p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                        continue
                    vec = self._embed_fn(img_p)
                    if vec:
                        self._refs[canonical].append(vec)

    def register_reference_vector(self, person_name: str, vector: List[float]) -> None:
        if person_name not in ALLOWED_PEOPLE:
            raise ValueError(f"Only {ALLOWED_PEOPLE} may be enrolled locally (got {person_name!r})")
        self._refs[person_name].append(list(vector))

    def identify(self, frame_path: Optional[Path] = None, *, probe_vector: Optional[List[float]] = None) -> Tuple[str, float]:
        """Return strictly ('Nikolas' | 'Nacariah' | 'unknown', similarity_score). Never guesses random names."""
        vec = probe_vector if probe_vector is not None else (self._embed_fn(frame_path) if frame_path else None)
        if not vec:
            return "unknown", 0.0
        best_person = "unknown"
        best_score = 0.0
        for canonical in ALLOWED_PEOPLE:
            for ref in self._refs.get(canonical, []):
                sc = _cosine_vec(vec, ref)
                if sc > best_score:
                    best_score = sc
                    best_person = canonical
        if best_score >= self.match_threshold and best_person in ALLOWED_PEOPLE:
            return best_person, round(best_score, 4)
        return "unknown", round(best_score, 4)


class KnoxPresenceTracker:
    """Debounced KNOX workstation presence tracker (present <-> away) with JSON state + JSONL transition log."""

    def __init__(
        self,
        state_path: Optional[Path] = None,
        log_path: Optional[Path] = None,
        *,
        away_debounce_s: float = 12.0,
    ) -> None:
        self.state_path = Path(state_path) if state_path else DEFAULT_PRESENCE_JSON
        self.log_path = Path(log_path) if log_path else DEFAULT_PRESENCE_LOG
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.away_debounce_s = float(away_debounce_s)
        self._state: Dict[str, Any] = {
            "status": "away",
            "current_person": None,
            "person_count": 0,
            "since_ts": time.time(),
            "last_seen_ts": 0.0,
            "away_duration_s": 0.0,
            "presence_sessions": 0,
        }
        self._empty_since_ts: Optional[float] = None
        self._load()

    def _load(self) -> None:
        if self.state_path.is_file():
            try:
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "status" in data:
                    self._state.update(data)
            except Exception:
                pass

    def _save(self) -> None:
        self.state_path.write_text(json.dumps(self._state, indent=2), encoding="utf-8")

    def _log_transition(self, event: str, ts: float) -> None:
        rec = {
            "ts": round(ts, 2),
            "event": event,
            "status": self._state["status"],
            "current_person": self._state["current_person"],
            "person_count": self._state["person_count"],
            "away_duration_s": self._state["away_duration_s"],
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def update(self, *, person_count: int, person_label: Optional[str], now: Optional[float] = None) -> Optional[str]:
        """Update presence state; returns 'arrived' | 'departed' | None on debounced transitions."""
        ts = float(now if now is not None else time.time())
        cnt = max(0, int(person_count))
        lbl = person_label if (cnt > 0 and person_label in ("Nikolas", "Nacariah", "unknown")) else None
        transition: Optional[str] = None

        if cnt > 0:
            self._empty_since_ts = None
            prev_status = self._state["status"]
            self._state["last_seen_ts"] = ts
            self._state["person_count"] = cnt
            self._state["current_person"] = lbl
            if prev_status != "present":
                away_dur = round(max(0.0, ts - float(self._state.get("since_ts") or ts)), 1)
                self._state["status"] = "present"
                self._state["since_ts"] = ts
                self._state["away_duration_s"] = away_dur
                self._state["presence_sessions"] = int(self._state.get("presence_sessions", 0)) + 1
                transition = "arrived"
                self._log_transition("arrived", ts)
            self._save()
            return transition

        # cnt == 0: debounce brief glances away before flipping to 'away'
        self._state["person_count"] = 0
        if self._state["status"] == "present":
            if self._empty_since_ts is None:
                self._empty_since_ts = ts
            elif (ts - self._empty_since_ts) >= self.away_debounce_s:
                self._state["status"] = "away"
                self._state["current_person"] = None
                self._state["since_ts"] = ts
                self._state["away_duration_s"] = 0.0
                self._empty_since_ts = None
                transition = "departed"
                self._log_transition("departed", ts)
        else:
            self._state["away_duration_s"] = round(max(0.0, ts - float(self._state.get("since_ts") or ts)), 1)
        self._save()
        return transition

    def get_state(self) -> Dict[str, Any]:
        return dict(self._state)


class SenikEyesWatcher:
    """Always-on Cactus Mirage webcam watcher with independent cooldowns & Senik wake/TTS context injection."""

    def __init__(
        self,
        *,
        camera_index: int = 0,
        active_interval_s: float = 2.5,
        idle_interval_s: float = 5.0,
        cooldowns: Optional[Dict[str, float]] = None,
        identity_gate: Optional[LocalTwoPersonIdentityGate] = None,
        presence_tracker: Optional[KnoxPresenceTracker] = None,
        snapshot_dir: Optional[Path] = None,
        on_wake_event: Optional[Callable[[Dict[str, Any]], None]] = None,
        describe_fn: Optional[Callable[[Path], Dict[str, Any]]] = None,
        is_locked_fn: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.camera_index = int(camera_index)
        self.active_interval_s = float(active_interval_s)
        self.idle_interval_s = float(idle_interval_s)
        self.cooldowns = {
            "arrival_departure": 35.0,
            "person_count_shift": 25.0,
            "scene_movement": 50.0,
            "global_speech": 20.0,
            **(cooldowns or {}),
        }
        self.identity_gate = identity_gate or LocalTwoPersonIdentityGate()
        self.presence = presence_tracker or KnoxPresenceTracker()
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir else DEFAULT_SNAPSHOT_DIR
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.on_wake_event = on_wake_event
        self._describe_fn = describe_fn
        self._is_locked_fn = is_locked_fn
        self._mirage = None
        self._last_fire: Dict[str, float] = {}
        self._prev_person_count: int = 0
        self._prev_objects: set[str] = set()
        self._last_observation: Dict[str, Any] = {}
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._idle_mode = False

    def _get_mirage(self) -> Any:
        if self._mirage is None:
            os.environ["CACTUS_TELEMETRY"] = "0"
            import cactus
            self._mirage = cactus.Mirage()
        return self._mirage

    def _can_fire(self, category: str, now: float) -> bool:
        g_cd = self.cooldowns.get("global_speech", 20.0)
        if (now - self._last_fire.get("global_speech", 0.0)) < g_cd:
            return False
        cd = self.cooldowns.get(category, 30.0)
        return (now - self._last_fire.get(category, 0.0)) >= cd

    def _mark_fired(self, category: str, now: float) -> None:
        self._last_fire[category] = now
        self._last_fire["global_speech"] = now

    def parse_mirage_observation(self, raw: Dict[str, Any]) -> Tuple[int, List[str], str]:
        objs = raw.get("objects") if isinstance(raw, dict) else []
        person_count = 0
        obj_names: List[str] = []
        for o in (objs or []):
            if not isinstance(o, dict):
                continue
            name = str(o.get("name") or "").strip().lower()
            if not name:
                continue
            obj_names.append(name)
            if name in _PERSON_LABELS:
                person_count += 1
        scene = raw.get("scene") if isinstance(raw, dict) and isinstance(raw.get("scene"), dict) else {}
        summary = f"{scene.get('setting', 'room')}, {scene.get('lighting', 'normal')} lighting; objects={', '.join(obj_names[:6])}"
        return person_count, obj_names, summary

    def process_frame(self, frame_path: Path, *, now: Optional[float] = None, probe_vector: Optional[List[float]] = None) -> Dict[str, Any]:
        """Run one Mirage observation + identity gate + presence update + cooldown-gated wake trigger."""
        if self._is_locked_fn is not None and self._is_locked_fn():
            return {"locked": True, "reason": "TRAINING_LOCKED", "fired_event": None}
        ts = float(now if now is not None else time.time())
        raw = self._describe_fn(frame_path) if self._describe_fn else self._get_mirage().describe(str(frame_path))
        person_count, obj_names, summary = self.parse_mirage_observation(raw if isinstance(raw, dict) else {})

        if person_count > 0:
            person_label, id_score = self.identity_gate.identify(frame_path, probe_vector=probe_vector)
        else:
            person_label, id_score = "none", 0.0

        transition = self.presence.update(person_count=person_count, person_label=(None if person_label == "none" else person_label), now=ts)

        # Determine highest-priority visual event subject to independent cooldowns
        event_type: Optional[str] = None
        cooldown_cat: Optional[str] = None
        scene_delta = summary
        obj_set = set(obj_names)
        pres_state = self.presence.get_state()
        away_dur = float(pres_state.get("away_duration_s") or 0.0)

        if transition == "arrived":
            event_type = "presence_arrived"
            cooldown_cat = "arrival_departure"
            if away_dur >= 45.0:
                mins = int(away_dur // 60)
                away_txt = f"{mins}m {int(away_dur % 60)}s" if mins else f"{int(away_dur)}s"
                scene_delta = f"{person_label} returned to KNOX desk after {away_txt} away ({summary})"
            else:
                scene_delta = f"{person_label} arrived at KNOX desk ({summary})"
        elif transition == "departed":
            event_type = "presence_departed"
            cooldown_cat = "arrival_departure"
            scene_delta = f"KNOX desk now empty ({summary})"
        elif person_count >= 2 and self._prev_person_count <= 1:
            event_type = "co_presence"
            cooldown_cat = "person_count_shift"
            scene_delta = f"co_presence: {person_count} people at KNOX desk ({person_label} + visitor; {summary})"
        elif person_count != self._prev_person_count:
            event_type = "person_count_shift"
            cooldown_cat = "person_count_shift"
            scene_delta = f"person_count {self._prev_person_count} -> {person_count} ({summary})"
        elif self._prev_objects and len(obj_set ^ self._prev_objects) >= 2:
            event_type = "scene_movement"
            cooldown_cat = "scene_movement"
            added = sorted(obj_set - self._prev_objects)[:3]
            scene_delta = f"scene changed (+{', '.join(added) if added else 'motion'}): {summary}"

        self._prev_person_count = person_count
        self._prev_objects = obj_set

        _reaction_map = {
            "presence_arrived": ("happy_awake" if away_dur >= 45.0 else "attentive_wake"),
            "co_presence": "curious_peek",
            "person_count_shift": "curious_peek",
            "scene_movement": "curious_peek",
            "presence_departed": "sleepy_nod_off",
        }
        fired_event: Optional[Dict[str, Any]] = None
        if event_type and cooldown_cat and self._can_fire(cooldown_cat, ts):
            self._mark_fired(cooldown_cat, ts)
            face_reaction = _reaction_map.get(event_type, "attentive_wake")
            fired_event = {
                "event_type": event_type,
                "person_label": person_label,
                "identity_score": id_score,
                "person_count": person_count,
                "away_duration_s": round(away_dur, 1),
                "face_reaction": face_reaction,
                "scene_delta": scene_delta,
                "timestamp": round(ts, 2),
                "system_context": (
                    f"[SENIK EYES EVENT] type={event_type} | person={person_label} | count={person_count} | "
                    f"away_s={round(away_dur, 1)} | delta={scene_delta}. Respond briefly in-character as Senik."
                ),
            }
            if self.on_wake_event is not None:
                try:
                    self.on_wake_event(fired_event)
                except Exception:
                    pass
            else:
                self._default_wake_face_and_gateway(fired_event)

        self._last_observation = {
            "ts": round(ts, 2),
            "person_count": person_count,
            "person_label": person_label,
            "identity_score": id_score,
            "objects": obj_names[:10],
            "scene_summary": summary,
            "presence": self.presence.get_state(),
            "fired_event": fired_event,
        }
        return self._last_observation

    def _default_wake_face_and_gateway(self, ev: Dict[str, Any]) -> None:
        reaction = str(ev.get("face_reaction") or "attentive_wake")
        cmd = "IDLE_SLEEP" if reaction == "sleepy_nod_off" else "IDLE_WAKE"
        action = "sleep_clock" if reaction == "sleepy_nod_off" else "wake"
        try:
            BRIDGE_CMD_FILE.write_text(cmd, encoding="utf-8")
        except Exception:
            pass
        try:
            req = urllib.request.Request(
                "http://127.0.0.1:18080/api/face/idle",
                data=json.dumps({"action": action, "reaction": reaction}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=2.0) as r:
                r.read()
        except Exception:
            pass

    def capture_live_frame(self) -> Optional[Path]:
        try:
            import cv2
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(self.camera_index)
            if not cap.isOpened():
                return None
            frame = None
            for _ in range(3):
                ok, f = cap.read()
                if ok and f is not None:
                    frame = f
            cap.release()
            if frame is None:
                return None
            out = self.snapshot_dir / "latest_snapshot.jpg"
            cv2.imwrite(str(out), frame)
            return out
        except Exception:
            return None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_ev.clear()

        def _loop() -> None:
            while not self._stop_ev.is_set():
                snap = self.capture_live_frame()
                if snap is not None:
                    try:
                        self.process_frame(snap)
                    except Exception:
                        pass
                wait_s = self.idle_interval_s if self._idle_mode else self.active_interval_s
                self._stop_ev.wait(max(0.5, wait_s))

        self._thread = threading.Thread(target=_loop, daemon=True, name="SenikEyesWatcher")
        self._thread.start()

    def stop(self) -> None:
        self._stop_ev.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def get_status(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "running": bool(self._thread and self._thread.is_alive()),
            "camera_index": self.camera_index,
            "presence": self.presence.get_state(),
            "last_observation": self._last_observation,
            "cooldowns": dict(self.cooldowns),
        }
