import json
import os
import time
import threading

try:
    import serial
    import serial.tools.list_ports
    SERIAL_AVAILABLE = True
except ImportError:
    serial = None
    SERIAL_AVAILABLE = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CATEGORY_CONFIG_PATH = os.path.join(BASE_DIR, "signal_categories.json")
CLASSES_CONFIG_PATH = os.path.join(BASE_DIR, "models", "referee_classes.json")

LCD_COLS = 16
LCD_ROWS = 4
LCD_HEADER = "REFEREE SIGNAL"

# Fallback button mapping matching signal_categories.json
DEFAULT_SIGNAL_CATEGORIES = {
    "button1_no_buzzer": [
        "Point_Awarded",
        "Ball_In",
        "Ball_Out",
        "Catch",
        "Double_Contact",
        "Ball_Touched",
        "Blocking_Fault",
        "Misconduct_Warning",
        "Misconduct_Penalty",
        "Expulsion",
        "Disqualification",
        "End_Of_Set_Or_Match",
        "Change_Of_Ends",
    ],
    "button2_with_buzzer": [
        "Four_Hits",
        "Net_Touched_By_Player",
        "Reaching_Beyond_The_Net",
        "Penetration_Under_The_Net",
        "Attack_Hit_Fault",
        "Service_Order_Fault",
        "Double_Fault_And_Replay",
        "Delay_Warning",
        "Delay_Penalty",
        "Challenge_Request",
        "Ball_Not_Tossed",
        "Time_Out",
        "Substitution",
    ],
}

# Official volleyball calls that involve penalty cards (kept for compatibility)
CARD_CALL_NAMES = {
    "Delay_Warning",
    "Delay_Penalty",
    "Misconduct_Warning",
    "Misconduct_Penalty",
    "Expulsion",
    "Disqualification",
}

# USB-to-UART chip descriptions / HWIDs commonly used by ESP32 boards
ESP32_PORT_KEYWORDS = (
    "cp210",
    "ch340",
    "ch341",
    "ch910",
    "ftdi",
    "silicon labs",
    "usb serial",
    "usb-serial",
    "uart",
    "espressif",
    "usb jtag",
)


def load_signal_categories(
    config_path: str = CATEGORY_CONFIG_PATH,
    classes_path: str = CLASSES_CONFIG_PATH,
) -> dict[str, int]:
    """
    Load Button 1 (no buzzer) vs Button 2 (with buzzer) signal mapping from
    signal_categories.json and validate coverage against all 26 referee classes.
    """
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = DEFAULT_SIGNAL_CATEGORIES

    btn1_list = list(data.get("button1_no_buzzer", []))
    btn2_list = list(data.get("button2_with_buzzer", []))

    overlap = set(btn1_list) & set(btn2_list)
    if overlap:
        raise ValueError(f"Signals assigned to both Button 1 and Button 2: {sorted(overlap)}")

    mapping: dict[str, int] = {}
    for name in btn1_list:
        mapping[name] = 1
    for name in btn2_list:
        mapping[name] = 2

    if os.path.exists(classes_path):
        with open(classes_path, "r", encoding="utf-8") as f:
            known_classes = set(json.load(f))
        missing = known_classes - set(mapping.keys())
        if missing:
            raise ValueError(f"Unassigned signal classes in {config_path}: {sorted(missing)}")

    return mapping


SIGNAL_BUTTON_MAP = load_signal_categories()


def get_signal_button(signal_name: str, mapping: dict[str, int] | None = None) -> int | None:
    """Return 1 (Button 1, no buzzer), 2 (Button 2, with buzzer), or None if invalid."""
    if not signal_name:
        return None
    table = mapping if mapping is not None else SIGNAL_BUTTON_MAP
    if signal_name in table:
        return table[signal_name]
    norm = str(signal_name).strip().replace(" ", "_").lower()
    for k, btn in table.items():
        if k.lower() == norm:
            return btn
    return None


def _pad16(text: str) -> str:
    """Sanitize for ASCII serial pipe framing and pad/truncate to 16 chars."""
    clean = "".join(ch if 32 <= ord(ch) <= 126 else " " for ch in str(text))
    clean = clean.replace("|", "/")
    return f"{clean[:LCD_COLS]:<{LCD_COLS}}"


def format_signal_label(signal_name: str) -> str:
    """Convert internal class label (e.g. 'Delay_Warning') to clean uppercase text."""
    clean = "".join(ch if 32 <= ord(ch) <= 126 else " " for ch in str(signal_name or ""))
    clean = clean.replace("_", " ").replace("|", "/").strip()
    return " ".join(clean.split()).upper()


def _wrap_signal_name(signal_name: str, width: int = LCD_COLS, max_lines: int = 3) -> list[str]:
    """Word-wrap a referee signal label across up to `max_lines` rows of 16 characters."""
    label = format_signal_label(signal_name)
    if not label:
        return [" " * width] * max_lines

    words = label.split()
    lines = []
    current = ""

    for word in words:
        while len(word) > width:
            if current:
                lines.append(current)
                current = ""
                if len(lines) >= max_lines:
                    break
            lines.append(word[:width])
            word = word[width:]
            if len(lines) >= max_lines:
                break

        if len(lines) >= max_lines:
            break

        if not current:
            current = word
        elif len(current) + 1 + len(word) <= width:
            current = f"{current} {word}"
        else:
            lines.append(current)
            current = word
            if len(lines) >= max_lines:
                break

    if len(lines) < max_lines and current:
        lines.append(current)

    while len(lines) < max_lines:
        lines.append("")

    return [_pad16(line) for line in lines[:max_lines]]


def format_lcd_lines(eval_status: dict) -> list[str]:
    """
    Build 4 rows of 16 characters containing ONLY signal information
    (no confidence percentages or debug text).
    """
    state = eval_status.get("state", "IDLE")
    decision = eval_status.get("decision")

    if state == "LOCKED" and decision:
        sig_lines = _wrap_signal_name(decision, width=LCD_COLS, max_lines=3)
        return [_pad16(LCD_HEADER), sig_lines[0], sig_lines[1], sig_lines[2]]

    return [
        _pad16(LCD_HEADER),
        _pad16("READY"),
        _pad16(""),
        _pad16(""),
    ]


def find_esp32_port() -> str | None:
    """Auto-detect an ESP32 USB-Serial COM port, ignoring Bluetooth SPP ports."""
    if not SERIAL_AVAILABLE:
        return None

    try:
        ports = list(serial.tools.list_ports.comports())
    except Exception:
        return None

    for p in ports:
        hwid = (p.hwid or "").lower()
        desc = (p.description or "").lower()
        if "bthenum" in hwid or "bluetooth" in desc:
            continue
        combined = f"{desc} {hwid}"
        if any(kw in combined for kw in ESP32_PORT_KEYWORDS):
            return p.device
    return None


class ESP32LcdBridge:
    """
    Non-blocking serial bridge that arms confirmed AI signals on the ESP32
    for physical two-button confirmation (Button 1 = display only, Button 2 = buzzer + display).
    Unconfirmed AI frames are never sent to the LCD, and no AI thread ever blocks.
    """

    def __init__(
        self,
        port: str | None = None,
        baud: int = 115200,
        enabled: bool = True,
        only_locked: bool = True,
        analyze_interval: float = 0.10,
        keepalive_interval: float = 0.0,
        arm_hold_after_idle: float = 5.0,
        category_map: dict[str, int] | None = None,
    ):
        self.requested_port = port
        self.baud = baud
        self.enabled = enabled and SERIAL_AVAILABLE
        self.only_locked = only_locked
        self.analyze_interval = analyze_interval
        self.keepalive_interval = keepalive_interval
        self.arm_hold_after_idle = arm_hold_after_idle
        self.category_map = category_map if category_map is not None else SIGNAL_BUTTON_MAP

        self._ser = None
        self.connected_port: str | None = None
        self.last_error: str | None = None if SERIAL_AVAILABLE else "pyserial not installed"

        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)

        self._prev_eval_state: str = "IDLE"
        self._last_locked_decision: str | None = None
        self._idle_since: float | None = None
        self._is_armed: bool = False
        self._is_display_locked: bool = False

        self._desired_payload: str = "DISARM\n"
        self._pending_payload: str | None = None
        self._last_sent_payload: str | None = None
        self._last_sent_time: float = 0.0
        self._last_connect_attempt: float = 0.0
        self._rx_buffer: str = ""
        self._stopped = False

        self._thread = None
        if self.enabled:
            self._thread = threading.Thread(target=self._sender_loop, daemon=True)
            self._thread.start()

    def send_evaluation(self, eval_status: dict):
        """
        Monitor AI evaluator output without displaying anything on the LCD automatically.
        When AI confirms a signal (LOCKED), arm the ESP32 with category + label so the
        matching physical button can confirm and display it for 5 seconds.
        """
        if not self.enabled or self._stopped:
            return

        state = eval_status.get("state", "IDLE")
        decision = eval_status.get("decision")
        now = time.perf_counter()

        with self._condition:
            prev_state = self._prev_eval_state
            self._prev_eval_state = state

            # Never disturb an active 5-second button confirmation display window
            if self._is_display_locked:
                return

            if state == "LOCKED" and decision:
                self._idle_since = None
                is_new_lock = (prev_state != "LOCKED") or (decision != self._last_locked_decision)
                self._last_locked_decision = decision
                if not is_new_lock:
                    return

                btn = get_signal_button(decision, self.category_map)
                label = format_signal_label(decision)
                if btn is None or not label:
                    return

                payload = f"ARM|{btn}|{label}\n"
                self._is_armed = True
                self._desired_payload = payload
                self._pending_payload = payload
                self._condition.notify()
                return

            if state == "ANALYZING":
                # Preserve armed signal while referee finishes switching or reaching for button
                self._idle_since = None
                return

            # IDLE state: allow brief grace period so referee can lower hand & press button
            if state == "IDLE":
                self._last_locked_decision = None
                if self._is_armed:
                    if self._idle_since is None:
                        self._idle_since = now
                    elif (now - self._idle_since) >= self.arm_hold_after_idle:
                        self._is_armed = False
                        self._idle_since = None
                        self._desired_payload = "DISARM\n"
                        self._pending_payload = "DISARM\n"
                        self._condition.notify()

    def clear_evaluation(self):
        """Disarm any pending unpressed signal (e.g. on manual [r] reset)."""
        if not self.enabled or self._stopped:
            return
        with self._condition:
            self._prev_eval_state = "IDLE"
            self._last_locked_decision = None
            self._idle_since = None
            self._is_armed = False
            self._desired_payload = "DISARM\n"
            self._last_sent_payload = None
            self._pending_payload = "DISARM\n"
            self._condition.notify()

    def get_status_text(self) -> str:
        """Short status string for the OpenCV HUD."""
        if not self.enabled:
            return "ESP32: OFF"
        with self._lock:
            if self.connected_port:
                return f"ESP32: {self.connected_port}"
            if self.requested_port:
                return f"ESP32: Wait {self.requested_port}"
            return "ESP32: Scanning"

    def _try_connect(self):
        now = time.perf_counter()
        if (now - self._last_connect_attempt) < 2.0:
            return
        self._last_connect_attempt = now

        target_port = self.requested_port or find_esp32_port()
        if not target_port:
            return

        try:
            ser = serial.Serial()
            ser.port = target_port
            ser.baudrate = self.baud
            ser.timeout = 0.05
            ser.write_timeout = 0.3
            ser.dtr = False
            ser.rts = False
            ser.open()

            with self._lock:
                self._ser = ser
                self.connected_port = target_port
                self.last_error = None
                self._rx_buffer = ""
                self._is_display_locked = False
                self._last_sent_payload = None
                if self._is_armed:
                    self._pending_payload = self._desired_payload
            print(f"ESP32 LCD connected on {target_port} @ {self.baud} baud.")
        except Exception as exc:
            with self._lock:
                self._ser = None
                self.connected_port = None
                self.last_error = str(exc)

    def _close_serial(self):
        with self._lock:
            ser = self._ser
            self._ser = None
            self.connected_port = None
            self._rx_buffer = ""
            self._is_display_locked = False
        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass

    def _handle_esp32_line(self, line: str):
        msg = line.strip()
        if not msg:
            return
        with self._lock:
            if msg == "READY":
                self._last_sent_payload = None
                self._is_display_locked = False
                if self._is_armed and self._pending_payload is None:
                    self._pending_payload = self._desired_payload
            elif msg.startswith("ACK|"):
                # Button pressed: signal is now displayed for 5 seconds
                self._is_armed = False
                self._idle_since = None
                self._is_display_locked = True
                self._desired_payload = "DISARM\n"
                self._pending_payload = None
            elif msg == "DONE":
                # 5-second LCD window ended; ESP32 returned to READY
                self._is_display_locked = False
                self._is_armed = False
                self._idle_since = None
                self._last_locked_decision = None
                self._last_sent_payload = None

    def _check_esp32_rx(self):
        """Read ESP32 lifecycle lines (READY / ACK|... / DONE) without blocking."""
        ser = self._ser
        if ser is None:
            return
        try:
            waiting = ser.in_waiting
            if waiting <= 0:
                return
            chunk = ser.read(waiting).decode("ascii", errors="ignore")
            if not chunk:
                return
            self._rx_buffer = (self._rx_buffer + chunk)[-256:]
            while "\n" in self._rx_buffer:
                line, self._rx_buffer = self._rx_buffer.split("\n", 1)
                self._handle_esp32_line(line)
        except Exception as exc:
            with self._lock:
                self.last_error = str(exc)
            self._close_serial()

    def _check_idle_expiration(self):
        """Expire armed signal if user stays IDLE beyond grace period without pressing a button."""
        now = time.perf_counter()
        with self._lock:
            if (
                self._is_armed
                and not self._is_display_locked
                and self._idle_since is not None
                and (now - self._idle_since) >= self.arm_hold_after_idle
            ):
                self._is_armed = False
                self._idle_since = None
                self._desired_payload = "DISARM\n"
                self._pending_payload = "DISARM\n"

    def _sender_loop(self):
        while not self._stopped:
            if self._ser is None:
                self._try_connect()
                if self._ser is None:
                    with self._condition:
                        if not self._stopped:
                            self._condition.wait(timeout=0.25)
                    continue

            self._check_esp32_rx()
            self._check_idle_expiration()

            with self._condition:
                if self._pending_payload is None and not self._stopped:
                    self._condition.wait(timeout=0.10)
                if self._stopped:
                    break
                payload = self._pending_payload
                self._pending_payload = None
                already_sent = payload == self._last_sent_payload

            if payload is None or already_sent or self._ser is None:
                continue

            try:
                self._ser.write(payload.encode("ascii", errors="replace"))
                with self._lock:
                    self._last_sent_payload = payload
                    self._last_sent_time = time.perf_counter()
            except Exception as exc:
                with self._lock:
                    self.last_error = str(exc)
                self._close_serial()

    def close(self):
        self._stopped = True
        with self._condition:
            self._condition.notify_all()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)

        if self._ser is not None:
            try:
                self._ser.write(b"DISARM\n")
            except Exception:
                pass

        self._close_serial()
