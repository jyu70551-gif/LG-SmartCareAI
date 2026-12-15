"""Local web entry point for manual-based consultations."""

import base64
import json
import os
import re
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from urllib.parse import unquote, urlsplit
from uuid import uuid4
from dotenv import load_dotenv

from agent import (DISPLAY_ILLUSTRATIONS, KEEP_CODE, TERMINAL_STATES,
                   WASHER_TYPE_CHOICES, WASHER_TYPES, SelfCareAgent)
from case_store import JsonCaseStore, now
from cli import DEFAULT_ARCHIVE, ROOT
from manual_search import MANUAL_ALERTS, alerts_for, available_models
from support_knowledge import TOP_LOADER_DISPLAY_CODES
from reports import customer_report
import customer_page
import sound_consult
import tech_report


KST = timezone(timedelta(hours=9), name="KST")
ATTACHMENT_STATES = {"collecting_report", "checking_condition", "awaiting_action_result",
                     "collecting_attachments", "service_offered", "resolved", "service_declined"}
MAX_FILE = 25 * 1024 * 1024
MAX_FILES = 5
CATEGORIES = {
    "washer": "세탁기", "air_conditioner": "에어컨", "dryer": "건조기",
    "refrigerator": "냉장고", "other": "기타 가전",
}
IDENTIFIER = re.compile(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}")
STATE_FIELDS = ("pending", "condition", "asked_model", "asked_code", "results_only", "no_displayed_code",
                "check_total", "suggested_codes")
ASSETS = {"/": ("phone.html", "text/html"), "/chat": ("index.html", "text/html"),
          "/support-videos.json": ("support-videos.json", "application/json"),
          "/app.js": ("app.js", "text/javascript"),
          "/styles.css": ("styles.css", "text/css")}
ASSETS["/guides/washer-model-label-official.jpg"] = ("guides/washer-model-label-official.jpg", "image/jpeg")
for name in ("inlet-hose", "washer-load", "washer-controls", "washer-clean-tub",
             "washer-frozen-hose", "washer-stopped", "washer-clear-space"):
    photo_path = f"guides/{name}.jpg"
    ASSETS[f"/{photo_path}"] = (photo_path, "image/jpeg")
for photo in (*DISPLAY_ILLUSTRATIONS.values(), "drain-hose-down", "drain-hose-straight",
              "balance-laundry", "washer-door", "inlet-tap"):
    filename = f"guides/{photo}.png"
    ASSETS[f"/{filename}"] = (filename, "image/png")


def media_type(data: bytes) -> tuple[str, str] | None:
    if data.startswith(b"\xff\xd8\xff"):
        return "jpg", "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png", "image/png"
    if data.startswith(b"RIFF"):
        if data[8:12] == b"WEBP":
            return "webp", "image/webp"
        if data[8:12] == b"WAVE":
            return "wav", "audio/wav"
    if data.startswith(b"ID3") or (
        len(data) > 2 and data[0] == 255 and data[1] & 0xE0 == 0xE0 and data[1] & 0x06
    ):
        return "mp3", "audio/mpeg"
    if data[4:8] == b"ftyp":
        if data[8:12] in {b"M4A ", b"M4B "}:
            return "m4a", "audio/mp4"
        if data[8:12] == b"qt  ":
            return "mov", "video/quicktime"
        if data[8:12] in {b"isom", b"iso2", b"iso5", b"mp41", b"mp42", b"avc1", b"M4V ", b"MSNV"}:
            if b"soun" in data[:65_536] and b"vide" not in data[:65_536]:
                return "m4a", "audio/mp4"
            return "mp4", "video/mp4"
    if data.startswith(b"\x1a\x45\xdf\xa3") and b"webm" in data[:128]:
        header = data[:65_536]
        if (b"A_OPUS" in header or b"A_VORBIS" in header) and not any(
            codec in header for codec in (b"V_VP8", b"V_VP9", b"V_AV1")
        ):
            return "webm", "audio/webm"
        return "webm", "video/webm"
    if data.startswith(b"OggS") and (b"OpusHead" in data[:256] or b"vorbis" in data[:256]):
        return "ogg", "audio/ogg"
    return None


class SmartCareServer(ThreadingHTTPServer):
    def __init__(self, address, store=None, archive=DEFAULT_ARCHIVE):
        super().__init__(address, Handler)
        self.write_lock = Lock()
        self.store = store if store is not None else JsonCaseStore(ROOT / "database" / "cases")
        self.archive = archive


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        return

    def send_data(self, status, data, content_type, *, referrer_policy="no-referrer"):
        self.send_response(status)
        self.send_header("Content-Type", content_type if content_type.startswith(("image/", "audio/", "video/"))
                         else content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", referrer_policy)
        self.end_headers()
        self.wfile.write(data)

    def json_response(self, http_status, **values):
        self.send_data(http_status, json.dumps(values, ensure_ascii=False).encode("utf-8"), "application/json")

    def do_GET(self):
        if self.path == "/api/models":
            self.json_response(200, models=available_models(self.server.archive))
        elif self.path == "/api/cases":
            browser_id = self.browser_id()
            history = self.server.store.history(browser_id) if browser_id else []
            self.json_response(200, cases=[self.summary(case) for case in history])
        elif urlsplit(self.path).path in ASSETS:
            filename, media = ASSETS[urlsplit(self.path).path]
            policy = "strict-origin-when-cross-origin" if filename in {"index.html", "phone.html"} else "no-referrer"
            self.send_data(200, (ROOT / "frontend" / filename).read_bytes(), media, referrer_policy=policy)
        elif self.path.startswith("/tech/"):
            self.send_technician_page()
        else:
            page = re.fullmatch(r"/api/cases/([a-f0-9-]{36})/customer-page", self.path)
            if page and IDENTIFIER.fullmatch(page[1]) and self.send_customer_page(page[1]):
                return
            route = re.fullmatch(r"/api/cases/([a-f0-9-]{36})/media/([a-f0-9-]{36})", self.path)
            if route and all(IDENTIFIER.fullmatch(value) for value in route.groups()):
                if self.send_case_media(*route.groups()):
                    return
            self.json_response(404, error="페이지를 찾을 수 없어요.")

    def send_customer_page(self, case_id):
        """고객 리포트 페이지 (customer_page.py). 상담을 만든 브라우저만, 상담이 끝난 뒤에만 연다.
        소리 알림 상담(UC2)은 상담 중에도 열고, 소리 쉬운 말 리포트(sound_consult.customer_page)를 쓴다."""
        case = self.server.store.load(case_id) if self.browser_id() else None
        sound = bool(case and case.sound_alert and case.sound_alert.get("ctx"))
        opened = {"resolved", "service_submitted", "service_declined"} | ({sound_consult.STATUS, "service_requested"} if sound else set())
        if not case or case.browser_id != self.browser_id() or case.status not in opened:
            return False
        if sound:
            page = sound_consult.customer_page(case, f"http://{self.headers.get('Host') or '127.0.0.1:8765'}")
        else:
            page = customer_page.render(customer_report(case, self.server.archive))
        self.send_data(200, page.encode("utf-8"), "text/html")
        return True

    def send_case_media(self, case_id, media_id):
        case = self.server.store.load(case_id) if self.browser_id() else None
        if not case or case.browser_id != self.browser_id():
            return False
        for attachment in case.attachments:
            if attachment["id"] != media_id or not attachment["mime"].startswith(("image/", "video/", "audio/")):
                continue
            folder = (self.server.store.directory / "media" / case_id).resolve()
            path = (self.server.store.directory / attachment["path"]).resolve()
            if path.parent != folder:
                return False
            try:
                data = path.read_bytes()
            except FileNotFoundError:
                return False
            self.send_data(200, data, attachment["mime"])
            return True
        return False

    def local_only(self):
        # 기사 리포트는 기사 인증이 아직 없어서 이 PC(127.0.0.1)에서 열 때만 보여 준다.
        host = urlsplit("//" + (self.headers.get("Host") or "")).hostname
        return (self.client_address[0] in {"127.0.0.1", "::1"} and host in {"127.0.0.1", "localhost"}
                and not os.environ.get("SMARTCARE_PUBLIC_ORIGIN"))

    def send_technician_page(self):
        if not self.local_only() or not tech_report.available():
            self.json_response(404, error="페이지를 찾을 수 없어요.")
            return
        clip = re.fullmatch(r"/tech/clips/([\w-]{1,80}\.(mp3|wav))", self.path)
        if clip:
            data = tech_report.clip_bytes(clip[1])
            if data is None:
                self.json_response(404, error="녹음 클립을 찾을 수 없어요.")
            else:
                self.send_data(200, data, "audio/mpeg" if clip[2] == "mp3" else "audio/wav")
            return
        if self.path == "/tech/kpi":
            self.send_data(200, tech_report.kpi_html(self.server.store.directory).encode("utf-8"), "text/html")
            return
        route = re.fullmatch(r"/tech/([a-f0-9-]{36})", self.path)
        case = self.server.store.load(route[1]) if route and IDENTIFIER.fullmatch(route[1]) else None
        if case is None or case.status != "service_submitted":
            self.json_response(404, error="A/S 접수된 상담만 기사 리포트를 볼 수 있어요.")
            return
        html = tech_report.technician_html(case, self.server.store.directory)
        self.send_data(200, html.encode("utf-8"), "text/html")

    def save_technician_result(self):
        # 방문 결과 기록: 기사 리포트와 같은 이유로 이 PC에서만 받는다.
        route = re.fullmatch(r"/tech/([a-f0-9-]{36})/result", self.path)
        if not self.local_only() or not tech_report.available() or not route or not IDENTIFIER.fullmatch(route[1]):
            self.json_response(404, error="페이지를 찾을 수 없어요.")
            return
        case = self.server.store.load(route[1])
        if case is None:
            self.json_response(404, error="상담을 찾을 수 없어요.")
            return
        visit = tech_report.save_visit(self.server.store.directory, case, self.read_json())
        self.json_response(200, visit=visit)

    def browser_id(self):
        value = self.headers.get("X-SmartCare-Browser", "")
        return value if IDENTIFIER.fullmatch(value) else None

    @staticmethod
    def summary(case):
        return {key: getattr(case, key) for key in (
            "case_id", "model", "category", "washer_type", "device_id", "device_name", "error_code", "display_label", "status",
            "created_at", "updated_at", "previous_case_id", "evidence_submitted_at",
        )}

    def save_agent(self, agent):
        agent.case.agent_state = {key: getattr(agent, key) for key in STATE_FIELDS}
        self.server.store.save(agent.case)

    def link_device_history(self, case, previous=None):
        related = []
        if case.browser_id and case.device_id:
            related = [item for item in self.server.store.history(case.browser_id)
                       if item.device_id == case.device_id and item.category == case.category
                       and item.model == case.model and item.case_id != case.case_id]
        if previous and all(item.case_id != previous.case_id for item in related):
            related.insert(0, previous)
        case.related_case_ids = [item.case_id for item in related]
        case.device_history = [
            {
                **self.summary(item),
                "symptoms": item.symptoms,
                "service_detail": item.service_detail,
                "actions": [
                    {key: action.get(key) for key in ("instruction", "performed", "result", "offered_at", "responded_at")}
                    for action in item.actions
                ],
            }
            for item in related
        ]

    def restore_agent(self, case):
        agent = SelfCareAgent(self.server.archive, model=case.model, web=True)
        agent.case = case
        for key in STATE_FIELDS:
            if key in case.agent_state:
                setattr(agent, key, case.agent_state[key])
        return agent

    def open_case(self, case):
        chain = [case]
        seen = {case.case_id}
        while chain[-1].previous_case_id and chain[-1].previous_case_id not in seen:
            previous = self.server.store.load(chain[-1].previous_case_id)
            if not previous or previous.browser_id != case.browser_id:
                break
            seen.add(previous.case_id)
            chain.append(previous)
        agent = self.restore_agent(case)
        product = agent.image_washer_type()
        history = []
        for item in reversed(chain):
            for original in item.messages:
                message = dict(original)
                if message.get("illustration") == "washer-error-display":
                    message["illustration"] = DISPLAY_ILLUSTRATIONS.get(product)
                elif product != "top_loader" and message.get("illustration") == "washer-door":
                    message.pop("illustration")
                history.append(message)
        self.respond_with_case(agent, None, history=history,
                               attachment_names=[a["name"] for a in case.attachments])

    def read_body(self, limit):
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= limit:
            raise ValueError("제출 내용이 비어 있거나 크기 제한을 초과했어요.")
        data = self.rfile.read(length)
        if len(data) != length:
            raise ValueError("제출 내용을 모두 받지 못했어요.")
        return data

    def read_json(self):
        if self.headers.get_content_type() != "application/json":
            raise ValueError("잘못된 요청 형식이에요.")
        payload = json.loads(self.body)
        if not isinstance(payload, dict):
            raise ValueError("잘못된 요청 형식이에요.")
        return payload

    def do_POST(self):
        port = self.server.server_port
        origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
        public = urlsplit(os.environ.get("SMARTCARE_PUBLIC_ORIGIN", ""))
        if public.scheme == "https" and public.netloc and public.path in {"", "/"}:
            origins.add(f"https://{public.netloc}")
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        if not any(urlsplit(allowed).netloc == host and (not origin or origin == allowed) for allowed in origins):
            self.json_response(403, error="이 웹페이지에서 요청을 다시 시도해 주세요.")
            return
        try:
            limit = MAX_FILE if self.path.endswith("/attachment") else 5 * 1024 * 1024 if self.path == "/api/model-photo" else 32_768
            self.body = self.read_body(limit)
            if self.path == "/api/model-photo":
                self.handle_post()
            else:
                with self.server.write_lock:
                    self.handle_post()
        except (json.JSONDecodeError, UnicodeError):
            self.json_response(400, error="잘못된 요청 형식이에요.")
        except ValueError as exc:
            self.json_response(400, error=str(exc))
        except OSError:
            self.json_response(500, error="상담 기록을 저장하지 못했어요.")

    def handle_post(self):
        if self.path == "/api/model-photo":
            image = media_type(self.body)
            if not image or image[1] not in {"image/jpeg", "image/png", "image/webp"}:
                raise ValueError("JPG, PNG 또는 WebP 사진을 선택해 주세요.")
            if not os.environ.get("OPENAI_API_KEY"):
                self.json_response(503, error="사진 확인 기능을 사용할 수 없어요. 모델명을 직접 입력하거나 목록에서 선택해 주세요.")
                return
            from openai import OpenAI, OpenAIError
            try:
                encoded = base64.b64encode(self.body).decode("ascii")
                with OpenAI(timeout=25, max_retries=0) as client:
                    response = client.responses.create(
                        model=os.environ.get("OPENAI_MODEL") or "gpt-4.1-mini", store=False,
                        instructions=("제품 라벨에서 명확히 읽히는 모델명만 추출하세요. 외관으로 모델을 추측하지 마세요. "
                                      "JSON 객체로 model에 모델명을 쓰고, 확실하지 않으면 null을 쓰세요."),
                        input=[{"role": "user", "content": [
                            {"type": "input_text", "text": "라벨의 모델명을 읽어 주세요."},
                            {"type": "input_image", "image_url": f"data:{image[1]};base64,{encoded}"},
                        ]}], text={"format": {"type": "json_object"}}, max_output_tokens=100,
                    )
                result = json.loads(response.output_text) if response.status == "completed" else {}
                model = result.get("model") if isinstance(result, dict) else None
                model = model.strip().upper() if isinstance(model, str) else None
                if not model or not re.fullmatch(r"[A-Z0-9.-]{2,40}", model):
                    model = None
                self.json_response(200, model=model)
            except (OpenAIError, ValueError, AttributeError):
                self.json_response(503, error="사진을 확인하지 못했어요. 다시 시도하거나 모델명을 직접 입력해 주세요.")
            return
        if self.path.startswith("/tech/"):
            self.save_technician_result()
            return
        if self.path == "/api/cases":
            payload = self.read_json()
            model = payload.get("model")
            if model is not None and (
                not isinstance(model, str) or not re.fullmatch(r"[A-Z0-9.-]{2,40}", model)
            ):
                raise ValueError("제품 라벨의 모델명을 확인해 주세요.")
            category, device_id, device_name = (payload.get("category", "washer"),
                                                payload.get("device_id"), payload.get("device_name"))
            if not isinstance(category, str) or category not in CATEGORIES:
                raise ValueError("제품 유형을 선택해 주세요.")
            if device_id is not None and (
                not isinstance(device_id, str) or not IDENTIFIER.fullmatch(device_id) or not self.browser_id()
            ):
                raise ValueError("등록된 기기를 다시 선택해 주세요.")
            if device_name is not None and (not isinstance(device_name, str) or len(device_name) > 60):
                raise ValueError("기기 이름은 60자까지 입력할 수 있어요.")
            guidance_mode = payload.get("guidance_mode", "hybrid")
            if guidance_mode not in ("hybrid", "manual_only"):
                raise ValueError("안내 방식이 올바르지 않아요.")
            washer_type = payload.get("washer_type")
            if washer_type is not None and (
                category != "washer" or model or not isinstance(washer_type, str) or washer_type not in WASHER_TYPES
            ):
                raise ValueError("사용 중인 세탁기 유형을 확인해 주세요.")
            self.start_case(model, category, device_id, device_name, guidance_mode=guidance_mode, washer_type=washer_type)
            return
        if self.path == "/api/cases/sound":
            # 소리 알림을 누르고 들어온 고객: 알림의 감지 내용으로 소리 알림 상담을 시작한다 (sound_consult.py).
            if not self.browser_id():
                raise ValueError("이 브라우저에서 상담을 시작할 수 없어요. 페이지를 새로 고쳐 주세요.")
            alert_id = self.read_json().get("sound")
            alert = sound_consult.fetch_alert(alert_id)
            agent = SelfCareAgent(self.server.archive, web=True)
            agent.case.browser_id = self.browser_id()
            message = sound_consult.start(agent, alert_id, alert)
            self.save_agent(agent)
            self.respond_with_case(agent, message)
            return
        match = re.fullmatch(r"/api/cases/([a-f0-9-]{36})/(message|report|edit-report|attachment|finish-media|schedule|open|recur)", self.path)
        case = self.server.store.load(match[1]) if match and IDENTIFIER.fullmatch(match[1]) else None
        if case is None or case.browser_id != self.browser_id():
            self.json_response(404, error="상담을 찾을 수 없어요. 새 상담을 시작해 주세요.")
            return
        if match[2] == "open":
            self.open_case(case)
            return
        if match[2] == "recur":
            if case.status != "resolved":
                raise ValueError("해결된 상담에서만 재발 상담을 시작할 수 있어요.")
            self.start_case(case.model, case.category, case.device_id, case.device_name, previous=case,
                            guidance_mode=case.guidance_mode, washer_type=case.washer_type)
            return
        agent = self.restore_agent(case)
        if match[2] == "message":
            text = self.read_json().get("text")
            if not isinstance(text, str) or not 0 < len(text.strip()) <= 3000:
                raise ValueError("메시지를 1~3,000자로 입력해 주세요.")
            if case.status in TERMINAL_STATES:
                raise ValueError("이 상담의 대화가 종료됐어요.")
            if case.status == sound_consult.STATUS:
                if len(text.strip()) > 300:
                    raise ValueError("질문은 300자까지 입력할 수 있어요.")
                message = sound_consult.handle(agent, text.strip())
            else:
                message = agent.handle(text.strip())
            self.save_agent(agent)
            self.respond_with_case(agent, message)
        elif match[2] == "report":
            if case.status != "collecting_report":
                raise ValueError("현재 상담에서 증상 기록을 요청하지 않았어요.")
            detail, fields = self.report_payload()
            case.service_detail = detail
            case.report_details = fields
            message = agent.report_saved()
            self.save_agent(agent)
            self.respond_with_case(agent, message)
        elif match[2] == "edit-report":
            if not case.service_detail:
                raise ValueError("먼저 증상 기록을 저장해 주세요.")
            detail, fields = self.report_payload()
            message = None
            if (detail, fields) != (case.service_detail, case.report_details):
                case.service_detail, case.report_details = detail, fields
                # 소리 알림 상담은 증상을 고쳐도 매뉴얼 안내로 다시 시작하지 않고 기록만 바꾼다.
                if not case.service_request and case.status != "service_submitted" and not case.sound_alert:
                    message = agent.reassess_report()
                self.save_agent(agent)
            self.respond_with_case(agent, message)
        elif match[2] == "finish-media":
            if case.status != "collecting_attachments":
                raise ValueError("증상 기록을 먼저 저장해 주세요.")
            self.read_json()
            case.media_collected_at = now()
            message = agent.reply(agent.offer_service(case.service_reason or "report_for_service", "기사님이 확인할 증상 기록을 저장했어요."))
            self.save_agent(agent)
            self.respond_with_case(agent, message)
        elif match[2] == "attachment":
            if case.status not in ATTACHMENT_STATES:
                raise ValueError("증상 자료는 A/S 연결 요청 전에 첨부할 수 있어요.")
            self.save_attachment(case)
        else:
            self.submit_schedule(agent)

    def submit_schedule(self, agent):
        case = agent.case
        if case.status not in {"service_requested", "service_submitted"}:
            raise ValueError("A/S 연결에 동의한 후 희망 일정을 제출해 주세요.")
        payload = self.read_json()
        if case.service_request:
            self.respond_with_case(agent, None)
            return
        date, time = payload.get("date"), payload.get("time")
        if (not isinstance(date, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date)
                or not isinstance(time, str) or not re.fullmatch(r"\d{2}:\d{2}", time)):
            raise ValueError("희망 방문 날짜와 시간을 선택해 주세요.")
        try:
            preferred = datetime.fromisoformat(f"{date}T{time}").replace(tzinfo=KST)
        except ValueError:
            raise ValueError("유효한 방문 날짜와 시간을 선택해 주세요.") from None
        if not (9 * 60 <= preferred.hour * 60 + preferred.minute <= 18 * 60):
            raise ValueError("방문 희망 시간은 오전 9시부터 오후 6시까지 선택해 주세요.")
        if preferred <= datetime.now(KST):
            raise ValueError("현재 시각 이후의 방문 일정을 선택해 주세요.")
        phone = payload.get("phone", "")
        if not isinstance(phone, str) or (
            phone.strip() and (not re.fullmatch(r"[0-9+() -]{8,24}", phone.strip())
                               or not 8 <= len(re.sub(r"\D", "", phone)) <= 15)
        ):
            raise ValueError("연락받을 번호를 확인해 주세요.")
        # The local case is the handoff record until technician dispatch is integrated.
        case.service_request = {
            "request_id": str(uuid4()), "preferred_visit_at": preferred.isoformat(timespec="minutes"),
            "callback_phone": phone.strip() or None, "submitted_at": now(),
            "dispatch_status": "pending_integration",
        }
        previous_case = self.server.store.load(case.previous_case_id) if case.previous_case_id else None
        self.link_device_history(case, previous_case)
        case.status = "service_submitted"
        message = agent.reply("희망 방문 일정을 저장했어요. 아래에서 접수 내용을 확인해 주세요.")
        self.save_agent(agent)
        self.respond_with_case(agent, message)

    def start_case(self, model, category, device_id, device_name, previous=None, *, guidance_mode="hybrid", washer_type=None):
        agent = SelfCareAgent(self.server.archive, model=model, web=True)
        case = agent.case
        case.guidance_mode = guidance_mode
        case.washer_type = washer_type
        case.browser_id = self.browser_id()
        case.category, case.device_id, case.device_name = category, device_id, device_name
        self.link_device_history(case, previous)
        if previous:
            case.previous_case_id = previous.case_id
            agent.reply("이전 상담에서 해결한 증상이 다시 발생한 것으로 기록했어요. 이번에 나타난 증상을 확인할게요.")
        message = agent.start()
        self.save_agent(agent)
        if previous:
            self.open_case(case)
        else:
            self.respond_with_case(agent, message)

    def report_payload(self):
        payload = self.read_json()
        detail = payload.get("detail")
        if not isinstance(detail, str) or not 0 < len(detail.strip()) <= 3000:
            raise ValueError("상세 증상을 1~3,000자로 입력해 주세요.")
        fields = {}
        for key in ("purchase_period", "symptom_category", "cycle_stage", "first_observed", "frequency", "prior_actions"):
            value = payload.get(key, "")
            if not isinstance(value, str) or len(value) > 500:
                raise ValueError("추가 정보는 항목당 500자까지 입력할 수 있어요.")
            if value.strip():
                fields[key] = value.strip()
        return detail.strip(), fields

    def save_attachment(self, case):
        if self.headers.get_content_type() != "application/octet-stream":
            raise ValueError("잘못된 파일 요청 형식이에요.")
        if len(case.attachments) >= MAX_FILES:
            raise ValueError("한 상담에 최대 5개까지 첨부할 수 있어요.")
        data = self.body
        detected = media_type(data)
        if detected is None:
            raise ValueError("지원하는 사진, 영상 또는 녹음 파일을 첨부해 주세요.")
        extension, mime = detected
        file_id = str(uuid4())
        relative = f"media/{case.case_id}/{file_id}.{extension}"
        path = self.server.store.directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        original = unquote(self.headers.get("X-Filename", "")).replace("\\", "/").split("/")[-1]
        attachment = {"id": file_id, "name": original[:200] or path.name, "mime": mime,
                      "size": len(data), "path": relative, "uploaded_at": now()}
        case.attachments.append(attachment)
        try:
            self.server.store.save(case)
        except OSError:
            case.attachments.pop()
            path.unlink(missing_ok=True)
            raise
        self.json_response(201, attachment=attachment)

    def respond_with_case(self, agent, message, **extra):
        case = agent.case
        extra["selfcare"] = agent.selfcare_card()
        extra["check_topics"] = list(agent.more_checks().values())
        extra["safety_stop"] = case.service_reason == "safety_concern"
        extra["has_checks"] = any(item.get("symptom_revision", 0) == case.symptom_revision
                                  for item in case.checks)
        choices = {
            "checking_condition": ["네", "아니요", "확인 어려워요"],
            "awaiting_action_result": ["해결됐어요", "해봤지만 안 돼요", "아직 안 했어요", "조치하기 어려워요"],
            "service_offered": ["네", "아니요"],
        }.get(case.status, [])
        if case.status == "collecting":
            if agent.suggested_codes:  # 처음 보는 코드와 비슷한 등록 코드 후보
                choices = [*agent.suggested_codes, *([KEEP_CODE] if case.error_code else [])]
            elif case.category == "washer" and case.model:
                choices = [*alerts_for(agent.archive, case.model), "코드 없음", "코드 확인 어려움"]
            elif case.washer_type:
                # These buttons record what the customer sees. Guidance is
                # still matched separately against the selected washer type.
                codes = TOP_LOADER_DISPLAY_CODES if case.washer_type == "top_loader" else MANUAL_ALERTS
                choices = [*codes, "코드 없음", "코드 확인 어려움"]
            else:
                choices = ["모델명 확인 어려움"]
                extra["model_picker"] = case.category == "washer"
        elif case.status == "choosing_washer_type":
            choices = list(WASHER_TYPE_CHOICES.values())
        elif case.status == sound_consult.STATUS:
            choices = sound_consult.choices(case)
        if case.sound_alert and case.sound_alert.get("ctx"):
            extra["sound_alert"] = True
            clip = case.sound_alert["ctx"].get("clip")
            if clip:  # 감지된 소리 녹음 (as_agent/out/clips, 이 PC에서만 들림)
                extra["sound_clip"] = "/tech/clips/" + clip.rsplit("/", 1)[-1]
            if case.status in {sound_consult.STATUS, "service_requested"}:
                # 소리 알림 상담은 예약 전에도 고객 리포트를 볼 수 있다 (UC2와 같음).
                extra["customer_report"] = {"case_id": case.case_id, "status": case.status}
        if case.service_request:
            # The private callback number is available in the local handoff record only.
            extra["schedule"] = {key: value for key, value in case.service_request.items() if key != "callback_phone"}
        if case.status in {"resolved", "service_submitted", "service_declined"}:
            extra["customer_report"] = customer_report(case, agent.archive)
        if case.service_detail:
            extra.update(detail=case.service_detail, report_fields=case.report_details,
                         media=[{key: attachment[key] for key in ("id", "name", "mime")} for attachment in case.attachments])
        extra["can_attach"] = case.status in ATTACHMENT_STATES
        if message and case.messages and case.messages[-1].get("illustration"):
            extra["illustration"] = case.messages[-1]["illustration"]
        self.json_response(200, **self.summary(case), message=message, choices=choices,
                           related_count=len(case.related_case_ids), **extra)


if __name__ == "__main__":
    load_dotenv(ROOT / ".env")
    with SmartCareServer(("127.0.0.1", 8765)) as server:
        print("SmartCare 웹 상담: http://127.0.0.1:8765", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
