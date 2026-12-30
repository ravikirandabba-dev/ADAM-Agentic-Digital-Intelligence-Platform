"""
Desktop System Access Tools for ADAM.
Executes routine commands within persistent permissions (allowlisted apps, file search, volume control),
verifies window states and focus truthfully before claiming success, validates inputs with Pydantic,
prevents shell injection and path traversal, enforces centralized safety confirmation rules,
and pauses execution when the Windows workstation is locked.
"""

import ctypes
import json
import os
import re
import shutil
import stat
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List, Literal
from urllib.parse import urlparse
import webbrowser

import psutil
import win32clipboard
import win32con
import win32gui
import win32process
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from pycaw.pycaw import AudioUtilities

from adam.diagnostics import DiagnosticTracker
from adam.permissions import PermissionsManager
from adam.security import sanitize_error_message

# Strict allowlist of approved desktop applications (no shell=True, no arbitrary executables).
APP_MAP: Dict[str, str] = {
    "notepad": "notepad.exe",
    "note pad": "notepad.exe",
    "calculator": "calc.exe",
    "calc": "calc.exe",
    "file explorer": "explorer.exe",
    "explorer": "explorer.exe",
    "command prompt": "cmd.exe",
    "cmd": "cmd.exe",
    "terminal": "wt.exe",
    "powershell": "powershell.exe",
    "chrome": "chrome.exe",
    "google chrome": "chrome.exe",
    "edge": "msedge.exe",
    "microsoft edge": "msedge.exe",
    "vs code": "Code.exe",
    "vscode": "Code.exe",
    "code": "Code.exe",
    "visual studio code": "Code.exe",
    "windows terminal": "wt.exe",
    "paint": "mspaint.exe",
}

_APP_DISPLAY_NAMES: Dict[str, str] = {
    "notepad": "Notepad",
    "note pad": "Notepad",
    "calculator": "Calculator",
    "calc": "Calculator",
    "file explorer": "File Explorer",
    "explorer": "File Explorer",
    "command prompt": "Command Prompt",
    "cmd": "Command Prompt",
    "terminal": "Terminal",
    "windows terminal": "Terminal",
    "powershell": "PowerShell",
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "edge": "Microsoft Edge",
    "microsoft edge": "Microsoft Edge",
    "vs code": "VS Code",
    "vscode": "VS Code",
    "code": "VS Code",
    "visual studio code": "VS Code",
    "paint": "Paint",
}

_DEFAULT_WINDOW_TIMEOUT_SECONDS = 3.5
_COLD_START_WINDOW_TIMEOUTS: Dict[str, float] = {
    "msedge.exe": 12.0,
    "code.exe": 12.0,
}
# Apps whose launched executable name matches the owning main-window process name
# (excludes launcher stubs such as wt.exe -> WindowsTerminal.exe and calc.exe -> CalculatorApp.exe).
_STRICT_EXE_IDENTITY_EXES = frozenset({
    "chrome.exe",
    "msedge.exe",
    "code.exe",
    "notepad.exe",
})

# Explicit file extension allowlist and denylist for find_and_open_file()
SAFE_FILE_EXTENSIONS = frozenset({
    ".txt", ".md", ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".csv",
    ".ppt", ".pptx", ".rtf", ".odt", ".ods", ".json", ".yaml", ".yml",
    ".xml", ".log", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp",
    ".svg", ".mp3", ".wav", ".flac", ".mp4", ".mkv", ".mov",
})

BLOCKED_FILE_EXTENSIONS = frozenset({
    ".exe", ".bat", ".cmd", ".ps1", ".psm1", ".psd1", ".msi", ".msp",
    ".vbs", ".vbe", ".js", ".jse", ".wsf", ".wsh", ".scr", ".com",
    ".pif", ".dll", ".sys", ".reg", ".hta", ".lnk", ".jar", ".py",
    ".pyw", ".sh", ".cpl", ".msc", ".application", ".gadget",
})

_SHELL_META_RE = re.compile(r"[&|;<>`$\n\r\"']")
_FILE_SEARCH_MAX_DEPTH = 4
_FILE_SEARCH_MAX_FILES = 5000
_FILE_SEARCH_TIMEOUT_SEC = 3.0
_CLIPBOARD_MAX_CHARS = 4096
_MAX_LISTED_WINDOWS = 20
_URL_CTRL_RE = re.compile(r"[\s\x00-\x1f\x7f]")


# -----------------------------------------------------------------------------
# Pydantic Input Validation Schemas
# -----------------------------------------------------------------------------

class LaunchAppArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    app_name: str = Field(..., min_length=1, max_length=64)


class SetVolumeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    percent: int = Field(..., ge=0, le=100)


class MuteAudioArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mute: bool = True


class FindFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(..., min_length=1, max_length=120)


class WindowControlArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: str = Field(..., min_length=1, max_length=100)
    action: Literal["focus", "switch", "minimize", "maximize", "restore", "close"]


class WriteClipboardArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(..., min_length=1, max_length=_CLIPBOARD_MAX_CHARS)


class OpenFolderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    folder: Literal["downloads", "documents", "desktop", "adam"]


class MediaControlArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["play_pause", "next", "previous"]


class OpenUrlArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    url: str = Field(..., min_length=8, max_length=2048)


_ALLOWED_FOLDER_ALIASES = frozenset({"all", "downloads", "documents", "desktop", "adam"})


class SearchFilesArgs(BaseModel):
    """Validated parameters for read-only file metadata search (never opens or reads file contents)."""

    folder: Literal["all", "downloads", "documents", "desktop", "adam"] = Field(
        default="all",
        description="Approved folder alias to search: 'downloads', 'documents', 'desktop', 'adam', or 'all'.",
    )
    query: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=120,
        description="Optional simple filename substring (no slashes, colons, or '..').",
    )
    extension: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=16,
        description="Optional safe file extension filter such as '.txt', 'pdf', or '.md'.",
    )
    sort_by: Literal["modified_desc", "name"] = Field(
        default="modified_desc",
        description="Sort order: 'modified_desc' (newest first) or 'name' (alphabetical).",
    )
    limit: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Maximum number of matching file metadata entries to return (1-10).",
    )

    @field_validator("query")
    @classmethod
    def _validate_query(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if ".." in cleaned or "/" in cleaned or "\\" in cleaned or ":" in cleaned:
            raise ValueError("Query must be a simple filename keyword without path characters.")
        return cleaned

    @field_validator("extension")
    @classmethod
    def _validate_extension(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip().lower()
        if not cleaned:
            return None
        if not cleaned.startswith("."):
            cleaned = f".{cleaned}"
        if ".." in cleaned or "/" in cleaned or "\\" in cleaned or ":" in cleaned:
            raise ValueError("Invalid file extension format.")
        if cleaned in BLOCKED_FILE_EXTENSIONS or cleaned not in SAFE_FILE_EXTENSIONS:
            raise ValueError(f"Extension '{cleaned}' is not in the approved safe file list.")
        return cleaned


# -----------------------------------------------------------------------------
# Windows Desktop Helpers
# -----------------------------------------------------------------------------

def is_workstation_locked() -> bool:
    """
    Checks if Windows desktop is currently locked (Ctrl+Alt+Del, lock screen, screensaver).
    OpenInputDesktop fails with ERROR_ACCESS_DENIED (5) when locked.
    """
    try:
        h_desktop = ctypes.windll.user32.OpenInputDesktop(0, False, 0x0001)
        if not h_desktop:
            return True
        ctypes.windll.user32.CloseDesktop(h_desktop)
        return False
    except Exception:
        # Fail closed: never treat a Win32 API failure as proof the workstation is unlocked.
        return True


def _get_desktop_name(h_desktop: Any) -> Optional[str]:
    """Reads the Win32 desktop name (UOI_NAME=2) safely; returns None on failure."""
    if not h_desktop:
        return None
    try:
        user32 = ctypes.windll.user32
        buf = ctypes.create_unicode_buffer(256)
        needed = ctypes.c_ulong(0)
        ok = user32.GetUserObjectInformationW(
            h_desktop,
            2,  # UOI_NAME
            buf,
            ctypes.sizeof(buf),
            ctypes.byref(needed),
        )
        if not ok:
            return None
        name = buf.value.strip()
        return name if name else None
    except Exception:
        return None


def _is_on_interactive_desktop() -> Tuple[bool, str]:
    """
    Verifies whether the current thread's Win32 desktop matches the active
    interactive input desktop (normally 'Default' on WinSta0).
    Fails closed if either desktop handle or name cannot be verified.
    """
    h_input = 0
    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32

        tid = kernel32.GetCurrentThreadId()
        h_current = user32.GetThreadDesktop(tid)
        current_name = _get_desktop_name(h_current)
        if not current_name:
            return False, "unknown_current_desktop"

        h_input = user32.OpenInputDesktop(0, False, 0x0001)  # DESKTOP_READOBJECTS
        if not h_input:
            return False, "unknown_input_desktop"

        input_name = _get_desktop_name(h_input)
        if not input_name:
            return False, "unknown_input_desktop"

        if current_name.lower() == input_name.lower():
            return True, current_name
        return False, f"isolated_desktop:{current_name}"
    except Exception:
        return False, "desktop_check_error"
    finally:
        if h_input:
            try:
                ctypes.windll.user32.CloseDesktop(h_input)
            except Exception:
                pass


def _desktop_isolation_message(target_label: str, reason_code: str) -> str:
    """Honest, actionable refusal message when running off the interactive desktop."""
    if reason_code.startswith("isolated_desktop:"):
        return (
            f"I can't open {target_label} visibly because ADAM is running on a hidden background desktop, sir. "
            "Please restart ADAM from your normal Windows session."
        )
    return (
        f"I couldn't verify that ADAM is running on your interactive Windows desktop, sir, "
        f"so I didn't launch {target_label}."
    )


def _is_reparse_point(path: Path) -> bool:
    """Detects symlinks and Windows NTFS junctions/reparse points."""
    try:
        if path.is_symlink():
            return True
        st = os.lstat(path)
        attrs = getattr(st, "st_file_attributes", 0)
        if attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400):
            return True
    except OSError:
        return True
    return False


def _matches_window(hwnd: int, keyword_lower: str) -> bool:
    """Strict window matching to avoid false positives on unrelated titles/classes."""
    try:
        if not (win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd)):
            return False
        title = win32gui.GetWindowText(hwnd).strip()
        if not title:
            return False
        title_l = title.lower()
        cls_l = win32gui.GetClassName(hwnd).lower()

        if keyword_lower in ("notepad", "note pad"):
            return cls_l == "notepad" or title_l == "notepad" or title_l.endswith("- notepad")
        if keyword_lower in ("calc", "calculator"):
            return "calculator" in title_l and cls_l in ("applicationframewindow", "calcframe")
        if keyword_lower in ("paint", "mspaint"):
            return cls_l in ("mspaintapp", "applicationframewindow") and "paint" in title_l
        if keyword_lower in ("explorer", "file explorer"):
            return cls_l in ("cabinetwclass", "explorewclass")
        if keyword_lower in ("chrome", "google chrome"):
            return cls_l == "chrome_widgetwin_1" and "google chrome" in title_l
        if keyword_lower in ("edge", "microsoft edge"):
            return cls_l == "chrome_widgetwin_1" and "microsoft edge" in title_l
        if keyword_lower in ("vs code", "visual studio code", "vscode", "code"):
            return cls_l == "chrome_widgetwin_1" and "visual studio code" in title_l
        if keyword_lower in ("terminal", "windows terminal"):
            return cls_l == "cascadia_hosting_window_class"
        if keyword_lower == "powershell":
            return cls_l in ("consolewindowclass", "cascadia_hosting_window_class") and "powershell" in title_l
        if keyword_lower in ("cmd", "command prompt"):
            return cls_l in ("consolewindowclass", "cascadia_hosting_window_class") and (
                "command prompt" in title_l or "cmd.exe" in title_l
            )
        return keyword_lower in title_l
    except Exception:
        return False


def _get_window_timeout_seconds(exe_name: str) -> float:
    """Returns cold-start timeout (12s for Edge/VS Code, 3.5s default for all other apps)."""
    return _COLD_START_WINDOW_TIMEOUTS.get((exe_name or "").strip().lower(), _DEFAULT_WINDOW_TIMEOUT_SECONDS)


def _window_matches_exe_identity(hwnd: int, expected_exe_name: str) -> bool:
    """
    Verifies a candidate window belongs to the intended executable and NOT a
    background WebView2, renderer, GPU, utility, or crashpad helper process.
    """
    expected = (expected_exe_name or "").strip().lower()
    if not expected:
        return True
    try:
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        if not pid or pid <= 0:
            return False
        proc = psutil.Process(pid)
        proc_name = (proc.name() or "").strip().lower()
        if proc_name == "msedgewebview2.exe":
            return False
        if proc_name != expected:
            return False
        cmdline = proc.cmdline() or []
        if any(str(arg).strip().lower().startswith("--type=") for arg in cmdline):
            return False
        return True
    except Exception:
        return False


def find_window(
    window_title_keyword: str,
    *,
    include_input_desktop: bool = False,
    expected_exe: Optional[str] = None,
) -> Optional[int]:
    """
    Finds an existing visible or minimized window matching keyword.
    By default returns ONLY handles valid in the current desktop (prevents Win32 Error 1400).
    Set include_input_desktop=True only when explicitly checking cross-desktop existence.
    When expected_exe is supplied, rejects helper/WebView2/mismatched-executable windows.
    """
    keyword_lower = window_title_keyword.lower().strip()
    if not keyword_lower:
        return None
    found_hwnd: Optional[int] = None

    def enum_cb(hwnd, extra):
        nonlocal found_hwnd
        if found_hwnd is not None:
            return
        if _matches_window(hwnd, keyword_lower):
            if expected_exe and not _window_matches_exe_identity(hwnd, expected_exe):
                return
            if include_input_desktop or win32gui.IsWindow(hwnd):
                found_hwnd = hwnd

    # 1. Check current desktop via EnumWindows (handles are always valid here)
    try:
        win32gui.EnumWindows(enum_cb, None)
    except Exception:
        pass

    if found_hwnd is not None:
        return found_hwnd

    # 2. Optionally check interactive input desktop (read-only existence check or same-desktop daemon)
    if include_input_desktop:
        try:
            h_desk = ctypes.windll.user32.OpenInputDesktop(0, False, 0x01FF)
            if h_desk:
                try:
                    win32gui.EnumDesktopWindows(h_desk, enum_cb, None)
                finally:
                    ctypes.windll.user32.CloseDesktop(h_desk)
        except Exception:
            pass

    return found_hwnd


def window_exists_anywhere(
    window_title_keyword: str,
    *,
    expected_exe: Optional[str] = None,
) -> Tuple[Optional[int], bool]:
    """
    Checks for a matching window.
    Returns (hwnd_or_none, accessible_on_current_desktop).
    """
    local_hwnd = find_window(window_title_keyword, include_input_desktop=False, expected_exe=expected_exe)
    if local_hwnd is not None and win32gui.IsWindow(local_hwnd):
        return local_hwnd, True

    remote_hwnd = find_window(window_title_keyword, include_input_desktop=True, expected_exe=expected_exe)
    if remote_hwnd is not None:
        accessible = bool(win32gui.IsWindow(remote_hwnd))
        return remote_hwnd, accessible
    return None, False


def bring_window_to_foreground(hwnd: int) -> Tuple[bool, str]:
    """
    Restores and brings a window to the active foreground.
    Returns (has_focus: bool, outcome_detail: str).
    NEVER reports focus as granted when hwnd is invalid or active foreground window is 0.
    """
    try:
        if not hwnd or not win32gui.IsWindow(hwnd):
            return False, "invalid_window_handle"

        user32 = ctypes.windll.user32

        # 1. Restore if minimized
        if win32gui.IsIconic(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        else:
            win32gui.ShowWindow(hwnd, win32con.SW_SHOW)

        # 2. Unlock Windows foreground restriction via simulated ALT keypress
        user32.keybd_event(0x12, 0, 0, 0)         # ALT down
        user32.keybd_event(0x12, 0, 0x0002, 0)    # ALT up

        # 3. Promote window to top of z-order
        win32gui.SetWindowPos(
            hwnd, win32con.HWND_TOPMOST, 0, 0, 0, 0,
            win32con.SWP_NOMOVE | win32con.SWP_NOSIZE | win32con.SWP_SHOWWINDOW
        )
        win32gui.SetWindowPos(
            hwnd, win32con.HWND_NOTOPMOST, 0, 0, 0, 0,
            win32con.SWP_NOMOVE | win32con.SWP_NOSIZE | win32con.SWP_SHOWWINDOW
        )

        # 4. Request focus via SetForegroundWindow & SwitchToThisWindow
        try:
            win32gui.SetForegroundWindow(hwnd)
            win32gui.BringWindowToTop(hwnd)
        except Exception:
            pass

        user32.SwitchToThisWindow(hwnd, True)
        time.sleep(0.2)

        # 5. Strictly verify which window actually has foreground focus
        active_fg = win32gui.GetForegroundWindow()
        if not active_fg:
            return False, "no_foreground_window"
        if active_fg == hwnd:
            return True, "focused"

        try:
            active_title = win32gui.GetWindowText(active_fg).strip()
        except Exception:
            active_title = ""
        return False, f"focus_held_by_{active_title}" if active_title else "focus_held_by_another_window"

    except Exception as e:
        return False, sanitize_error_message(e, fallback="focus_error")


def wait_for_window(
    window_title_keyword: str,
    timeout_seconds: float = _DEFAULT_WINDOW_TIMEOUT_SECONDS,
    *,
    expected_exe: Optional[str] = None,
    poll_interval: float = 0.25,
) -> Tuple[Optional[int], bool]:
    """Polls until a matching main window appears (local or interactive desktop) or timeout expires."""
    deadline = time.monotonic() + max(0.0, float(timeout_seconds))
    sleep_s = max(0.05, min(float(poll_interval), 1.0))
    while True:
        hwnd, accessible = (
            window_exists_anywhere(window_title_keyword, expected_exe=expected_exe)
            if expected_exe
            else window_exists_anywhere(window_title_keyword)
        )
        if hwnd is not None:
            return hwnd, accessible
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(sleep_s, remaining))
    return None, False


def _validate_exe_candidate(raw_path: Any) -> Optional[str]:
    """
    Validates a discovered executable path safely without executing anything.
    Strips surrounding quotes, expands environment variables, normalizes to an
    absolute path, requires a '.exe' extension, and verifies it is an existing
    regular file (rejects scripts, directories, and nonexistent targets).
    """
    if not raw_path or not isinstance(raw_path, str):
        return None

    cleaned = raw_path.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
        cleaned = cleaned[1:-1].strip()
    if not cleaned or "\x00" in cleaned:
        return None

    expanded = os.path.expandvars(cleaned).strip()
    if not expanded or "\x00" in expanded:
        return None

    try:
        candidate = Path(os.path.abspath(expanded))
        if candidate.suffix.lower() != ".exe":
            return None
        if not candidate.exists():
            return None
        st = os.stat(candidate)
        if not stat.S_ISREG(st.st_mode):
            return None
        return str(candidate.resolve())
    except OSError:
        return None


def _lookup_windows_app_path(exe_name: str) -> Optional[str]:
    """
    Safely queries Windows App Paths registry keys across HKCU/HKLM (64-bit and 32-bit views).
    Never executes registry commands or registry-provided arguments.
    Returns a validated absolute path to an existing regular '.exe' file, or None.
    """
    if not exe_name or not isinstance(exe_name, str):
        return None
    clean_exe = exe_name.strip()
    if (
        not clean_exe.lower().endswith(".exe")
        or ".." in clean_exe
        or "/" in clean_exe
        or "\\" in clean_exe
        or "\x00" in clean_exe
    ):
        return None

    try:
        import winreg
    except ImportError:
        return None

    subkey = rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{clean_exe}"
    roots = (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE)
    views = (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY)

    for root in roots:
        for view in views:
            try:
                with winreg.OpenKey(root, subkey, 0, winreg.KEY_READ | view) as key:
                    val, _ = winreg.QueryValueEx(key, "")
                    validated = _validate_exe_candidate(val)
                    if validated:
                        return validated
            except (OSError, ValueError):
                continue

    return None


def resolve_allowed_executable(app_name: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Validates app_name against APP_MAP allowlist and resolves the executable path safely.
    Returns (display_name, resolved_exe_path, error_message).
    """
    if not app_name or not isinstance(app_name, str):
        return None, None, "Please specify which app to open, sir."

    raw = app_name.strip()
    if _SHELL_META_RE.search(raw) or ".." in raw or "/" in raw or "\\" in raw:
        return None, None, "That app name isn't allowed, sir."

    target_key = raw.lower()
    if target_key not in APP_MAP:
        return None, None, f"I don't have '{raw}' in my approved apps list, sir."

    exe_name = APP_MAP[target_key]
    display_name = _APP_DISPLAY_NAMES.get(target_key, raw.capitalize())

    # 1. Existing PATH lookup via shutil.which()
    resolved = _validate_exe_candidate(shutil.which(exe_name))

    # 2. Windows App Paths registry lookup (HKCU/HKLM, 64-bit & 32-bit views)
    if not resolved:
        resolved = _lookup_windows_app_path(exe_name)

    # 3–6. Safe Windows directories, WindowsApps, VS Code special-case, and explicit app fallbacks
    if not resolved:
        exe_lower = exe_name.lower()
        candidates: List[str] = [
            rf"%SystemRoot%\System32\{exe_name}",
            rf"%SystemRoot%\{exe_name}",
            rf"%LOCALAPPDATA%\Microsoft\WindowsApps\{exe_name}",
        ]
        if exe_lower == "code.exe":
            candidates.extend([
                r"%LOCALAPPDATA%\Programs\Microsoft VS Code\Code.exe",
                r"%ProgramFiles%\Microsoft VS Code\Code.exe",
                r"%ProgramFiles(x86)%\Microsoft VS Code\Code.exe",
            ])
            # Safely map sibling bin/code.cmd -> Code.exe without executing any .cmd via shell
            code_cmd = shutil.which("code.cmd")
            if code_cmd:
                candidates.append(str(Path(code_cmd).resolve().parent.parent / "Code.exe"))
        elif exe_lower == "chrome.exe":
            candidates.extend([
                r"%ProgramFiles%\Google\Chrome\Application\chrome.exe",
                r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe",
                r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe",
            ])
        elif exe_lower == "msedge.exe":
            candidates.extend([
                r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe",
                r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe",
            ])

        for cand in candidates:
            validated = _validate_exe_candidate(cand)
            if validated:
                resolved = validated
                break

    if not resolved:
        return display_name, None, f"I couldn't find {display_name} installed on this laptop, sir."

    return display_name, resolved, None


def normalize_command_text(text: str) -> str:
    """
    Strips leading assistant name invocations, greetings, and polite preambles.
    Examples:
      'Adam, open Notepad' -> 'open Notepad'
      'Hey Adam, please open Notepad' -> 'open Notepad'
      'Can you open Notepad' -> 'open Notepad'
    """
    cleaned = text.strip()
    cleaned = re.sub(r"^(?:(?:hey|hi|hello|ok|okay)?\s*adam\s*[,:]?\s*)+", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"^(?:can\s+you\s+(?:please\s+)?|could\s+you\s+(?:please\s+)?|please\s+)", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned


def _list_explorer_hwnds() -> set:
    """Returns handles of currently open File Explorer windows on the current desktop."""
    handles = set()

    def _cb(hwnd, _extra):
        try:
            if (win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd)) and win32gui.IsWindow(hwnd):
                if win32gui.GetClassName(hwnd).lower() in ("cabinetwclass", "explorewclass"):
                    handles.add(hwnd)
        except Exception:
            pass

    try:
        win32gui.EnumWindows(_cb, None)
    except Exception:
        pass
    return handles


def _title_matches_folder(title: str, folder_name: str) -> bool:
    """Matches an Explorer window title strictly to the requested folder name."""
    title_l = (title or "").strip().lower()
    folder_l = (folder_name or "").strip().lower()
    if not title_l or not folder_l:
        return False
    return (
        title_l == folder_l
        or title_l.startswith(f"{folder_l} - ")
        or title_l.endswith(f" - {folder_l}")
    )


def _find_explorer_window_for_folder(folder_name: str, *, exclude_hwnds: Optional[set] = None) -> Optional[int]:
    """Finds a visible/minimized File Explorer window whose title matches folder_name."""
    excluded = exclude_hwnds or set()
    found_hwnd: Optional[int] = None

    def _cb(hwnd, _extra):
        nonlocal found_hwnd
        if found_hwnd is not None or hwnd in excluded:
            return
        try:
            if not ((win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd)) and win32gui.IsWindow(hwnd)):
                return
            if win32gui.GetClassName(hwnd).lower() not in ("cabinetwclass", "explorewclass"):
                return
            title = win32gui.GetWindowText(hwnd).strip()
            if _title_matches_folder(title, folder_name):
                found_hwnd = hwnd
        except Exception:
            pass

    try:
        win32gui.EnumWindows(_cb, None)
    except Exception:
        pass
    return found_hwnd


def _wait_for_explorer_folder(
    folder_name: str,
    existing_hwnds: set,
    timeout_seconds: float = 3.5,
) -> Tuple[Optional[int], bool]:
    """
    Polls until a new File Explorer window matching folder_name appears (or timeout).
    Returns (hwnd_or_none, reused_existing). Never matches unrelated Explorer windows.
    """
    start_time = time.monotonic()
    while time.monotonic() - start_time < timeout_seconds:
        new_hwnd = _find_explorer_window_for_folder(folder_name, exclude_hwnds=existing_hwnds)
        if new_hwnd is not None:
            return new_hwnd, False
        time.sleep(0.2)
    # Fallback check only if Explorer reused an already-open window for the exact same folder
    reused_hwnd = _find_explorer_window_for_folder(folder_name, exclude_hwnds=set())
    if reused_hwnd is not None:
        return reused_hwnd, True
    return None, False


class DesktopTools:
    @classmethod
    def launch_app(cls, app_name: str, *, confirmed: bool = False) -> Tuple[bool, str]:
        """
        Launches an allowlisted desktop app using shell=False or brings it forward.
        Verifies window presence and focus truthfully before claiming success.
        """
        allowed, status, reason = PermissionsManager.check_grant(
            "launch_apps",
            action_name="launch_app",
            confirmed=confirmed,
            workstation_locked=is_workstation_locked(),
        )
        if not allowed:
            return False, reason

        display_name, resolved_exe, err = resolve_allowed_executable(app_name)
        if err or not resolved_exe or not display_name:
            return False, err or "I couldn't validate that application, sir."

        # Refuse launching onto a hidden/isolated desktop (or if desktop identity can't be verified)
        on_interactive, desktop_status = _is_on_interactive_desktop()
        if not on_interactive:
            return False, _desktop_isolation_message(display_name, desktop_status)

        target_key = app_name.strip().lower()
        search_title = target_key
        if target_key in ("calc", "calculator"):
            search_title = "calculator"
        elif target_key in ("notepad", "note pad"):
            search_title = "notepad"

        exe_name = os.path.basename(resolved_exe).lower()
        identity_exe = exe_name if exe_name in _STRICT_EXE_IDENTITY_EXES else None
        wait_timeout = _get_window_timeout_seconds(exe_name)

        # 1. Check if window is ALREADY running
        existing_hwnd, accessible = (
            window_exists_anywhere(search_title, expected_exe=identity_exe)
            if identity_exe
            else window_exists_anywhere(search_title)
        )
        if existing_hwnd is not None:
            if not accessible:
                return False, f"{display_name} appears to be open on another desktop, sir, and I can't control it from this session."

            has_focus, focus_detail = bring_window_to_foreground(existing_hwnd)
            if has_focus:
                return True, f"{display_name}'s in front of you, sir."
            if focus_detail == "no_foreground_window":
                return False, f"{display_name} is running, sir, but I couldn't confirm it's visible and focused on your desktop."
            other_app = focus_detail.replace("focus_held_by_", "").strip()
            if other_app and focus_detail.startswith("focus_held_by_"):
                return True, f"{display_name}'s ready, sir, though Windows kept focus on {other_app}."
            return False, f"{display_name} is running, sir, though I couldn't bring it into focus."

        # 2. Launch new process WITHOUT shell=True
        try:
            proc = subprocess.Popen([resolved_exe], shell=False)
        except Exception as e:
            safe_err = sanitize_error_message(e, fallback="Couldn't start the process.")
            return False, f"I couldn't bring up {display_name}, sir. {safe_err}"

        # 3. Verify main window actually appeared (12s cold-start timeout for Edge/VS Code, 3.5s default)
        hwnd, accessible = (
            wait_for_window(search_title, timeout_seconds=wait_timeout, expected_exe=identity_exe)
            if identity_exe
            else wait_for_window(search_title, timeout_seconds=wait_timeout)
        )
        if hwnd is None:
            proc_running = False
            try:
                proc_running = proc is not None and proc.poll() is None
            except Exception:
                proc_running = False
            if proc_running:
                return False, f"I started {display_name}, sir, but its main window didn't appear within {wait_timeout:g} seconds."
            return False, f"I tried launching {display_name}, sir, but I couldn't verify its window appeared."

        if not accessible:
            return False, f"I started {display_name}, sir, but couldn't verify it's accessible on your desktop."

        has_focus, focus_detail = bring_window_to_foreground(hwnd)
        if has_focus:
            return True, f"I've opened {display_name}, sir."
        if focus_detail == "no_foreground_window":
            return False, f"I started {display_name}, sir, but couldn't confirm it's visible and focused on your desktop."
        other_app = focus_detail.replace("focus_held_by_", "").strip()
        if other_app and focus_detail.startswith("focus_held_by_"):
            return True, f"I've opened {display_name}, sir, though Windows kept focus on {other_app}."
        return False, f"I started {display_name}, sir, though I couldn't bring it into focus."

    @classmethod
    def set_volume(cls, percent: int, *, confirmed: bool = False) -> Tuple[bool, str]:
        """Sets Windows master playback volume level (0 - 100%)."""
        allowed, status, reason = PermissionsManager.check_grant(
            "volume_control",
            action_name="set_volume",
            confirmed=confirmed,
            workstation_locked=is_workstation_locked(),
        )
        if not allowed:
            return False, reason

        try:
            validated = SetVolumeArgs(percent=percent)
        except ValidationError:
            return False, "Please give me a volume level between 0 and 100, sir."

        try:
            scalar = validated.percent / 100.0
            speakers = AudioUtilities.GetSpeakers()
            volume = speakers.EndpointVolume
            volume.SetMasterVolumeLevelScalar(scalar, None)
            return True, f"Volume's at {validated.percent} percent, sir."
        except Exception as e:
            safe_err = sanitize_error_message(e, fallback="Audio endpoint unavailable.")
            return False, f"Couldn't adjust volume, sir. {safe_err}"

    @classmethod
    def mute_volume(cls, mute: bool = True, *, confirmed: bool = False) -> Tuple[bool, str]:
        """Mutes or unmutes Windows audio (respects workstation lock and permissions)."""
        allowed, status, reason = PermissionsManager.check_grant(
            "volume_control",
            action_name="mute_audio" if mute else "unmute_audio",
            confirmed=confirmed,
            workstation_locked=is_workstation_locked(),
        )
        if not allowed:
            return False, reason

        try:
            speakers = AudioUtilities.GetSpeakers()
            volume = speakers.EndpointVolume
            volume.SetMute(1 if mute else 0, None)
            state = "muted" if mute else "unmuted"
            return True, f"Audio's {state}, sir."
        except Exception as e:
            safe_err = sanitize_error_message(e, fallback="Audio endpoint unavailable.")
            return False, f"Couldn't toggle mute, sir. {safe_err}"

    @classmethod
    def _resolve_search_directories(cls, folder_alias: str) -> List[Path]:
        """Maps an approved folder alias strictly onto existing PermissionsManager allowed directories."""
        alias = (folder_alias or "all").strip().lower()
        allowed_dirs = PermissionsManager.get_allowed_directories()
        if alias == "all":
            return allowed_dirs
        return [d for d in allowed_dirs if d.name.lower() == alias]

    @classmethod
    def search_files(
        cls,
        folder: str = "all",
        query: Optional[str] = None,
        extension: Optional[str] = None,
        sort_by: str = "modified_desc",
        limit: int = 5,
        *,
        confirmed: bool = False,
    ) -> Dict[str, Any]:
        """
        Read-only metadata search inside allowed user folders.
        - Never opens files (never calls os.startfile).
        - Never reads file contents (inspects filename, extension, size, and mtime only).
        - Enforces workstation lock, file_search permission grant, safe extension allowlist,
          symlink/junction containment, depth, file-count, and timeout limits.
        """
        allowed, status, reason = PermissionsManager.check_grant(
            "file_search",
            action_name="search_files",
            confirmed=confirmed,
            workstation_locked=is_workstation_locked(),
        )
        if not allowed:
            return {
                "success": False,
                "error": reason,
                "spoken_summary": reason,
                "matches": [],
            }

        try:
            validated = SearchFilesArgs(
                folder=folder,
                query=query,
                extension=extension,
                sort_by=sort_by,
                limit=limit,
            )
        except ValidationError as exc:
            first_err = exc.errors()[0].get("msg", "Invalid search parameters.") if exc.errors() else "Invalid search parameters."
            msg = f"I couldn't run that file search, sir. {first_err}"
            return {
                "success": False,
                "error": first_err,
                "spoken_summary": msg,
                "matches": [],
            }

        target_dirs = cls._resolve_search_directories(validated.folder)
        if not target_dirs:
            msg = f"I don't have access to a '{validated.folder}' folder in your approved directories, sir."
            return {
                "success": False,
                "error": msg,
                "spoken_summary": msg,
                "matches": [],
            }

        lower_query = validated.query.lower() if validated.query else None
        ext_filter = validated.extension
        start_time = time.monotonic()
        files_scanned = 0
        timed_out = False
        collected: List[Tuple[float, str, Dict[str, Any]]] = []

        for base_dir in target_dirs:
            if not base_dir.exists() or _is_reparse_point(base_dir):
                continue
            try:
                base_resolved = base_dir.resolve(strict=True)
            except OSError:
                continue

            base_depth = len(base_resolved.parts)
            try:
                for root, dirs, files in os.walk(base_resolved, followlinks=False):
                    if (time.monotonic() - start_time) > _FILE_SEARCH_TIMEOUT_SEC or files_scanned >= _FILE_SEARCH_MAX_FILES:
                        timed_out = True
                        break

                    root_path = Path(root)
                    current_depth = len(root_path.parts) - base_depth
                    if current_depth >= _FILE_SEARCH_MAX_DEPTH:
                        dirs[:] = []
                    else:
                        dirs[:] = [
                            d for d in dirs
                            if d not in (".git", ".venv", "node_modules", "__pycache__")
                            and not _is_reparse_point(root_path / d)
                        ]

                    for filename in files:
                        files_scanned += 1
                        if files_scanned > _FILE_SEARCH_MAX_FILES or (time.monotonic() - start_time) > _FILE_SEARCH_TIMEOUT_SEC:
                            timed_out = True
                            break

                        lower_name = filename.lower()
                        if lower_query and lower_query not in lower_name:
                            continue

                        candidate = root_path / filename
                        if _is_reparse_point(candidate):
                            continue

                        ext = candidate.suffix.lower()
                        if ext in BLOCKED_FILE_EXTENSIONS or ext not in SAFE_FILE_EXTENSIONS:
                            continue
                        if ext_filter and ext != ext_filter:
                            continue

                        try:
                            resolved_file = candidate.resolve(strict=True)
                            if not resolved_file.is_relative_to(base_resolved):
                                continue
                            st = os.lstat(resolved_file)
                            if not stat.S_ISREG(st.st_mode):
                                continue
                        except (OSError, ValueError):
                            continue

                        mtime = float(st.st_mtime)
                        modified_iso = datetime.fromtimestamp(mtime).isoformat(timespec="seconds")
                        entry = {
                            "name": resolved_file.name,
                            "folder": base_resolved.name,
                            "relative_path": str(resolved_file.relative_to(base_resolved)),
                            "extension": ext,
                            "modified_iso": modified_iso,
                            "size_bytes": int(st.st_size),
                        }
                        collected.append((mtime, resolved_file.name.lower(), entry))

                    if timed_out:
                        break
            except Exception:
                continue
            if timed_out:
                break

        if validated.sort_by == "name":
            collected.sort(key=lambda item: item[1])
        else:
            collected.sort(key=lambda item: item[0], reverse=True)

        matches = [item[2] for item in collected[: validated.limit]]
        folder_label = (
            f"your {validated.folder.capitalize()} folder"
            if validated.folder != "all"
            else "your allowed folders"
        )
        ext_label = f" {ext_filter}" if ext_filter else ""

        if not matches:
            if timed_out:
                msg = f"I didn't find any matching{ext_label} files in {folder_label} before the search limit was reached, sir."
            else:
                msg = f"I didn't find any matching{ext_label} files in {folder_label}, sir."
            return {
                "success": True,
                "folder": validated.folder,
                "extension": ext_filter,
                "sort_by": validated.sort_by,
                "count": 0,
                "truncated": timed_out,
                "matches": [],
                "spoken_summary": msg,
            }

        top_name = matches[0]["name"]
        if validated.sort_by == "modified_desc":
            spoken = f"The most recently modified{ext_label} file in {folder_label} is {top_name}, sir."
        elif len(matches) == 1:
            spoken = f"I found one matching{ext_label} file in {folder_label}: {top_name}, sir."
        else:
            names_preview = ", ".join(m["name"] for m in matches[:3])
            spoken = f"I found {len(collected)} matching{ext_label} files in {folder_label}, including {names_preview}, sir."

        return {
            "success": True,
            "folder": validated.folder,
            "extension": ext_filter,
            "sort_by": validated.sort_by,
            "count": len(matches),
            "total_matches": len(collected),
            "truncated": timed_out,
            "matches": matches,
            "spoken_summary": spoken,
        }

    @classmethod
    def open_folder(cls, folder_alias: str, *, confirmed: bool = False) -> Tuple[bool, str]:
        """
        Safely opens an approved directory in File Explorer using shell=False.
        Rejects arbitrary filesystem paths, 'all', path traversal, and reparse points.
        """
        allowed, status, reason = PermissionsManager.check_grant(
            "file_search",
            action_name="open_folder",
            confirmed=confirmed,
            workstation_locked=is_workstation_locked(),
        )
        if not allowed:
            return False, reason

        alias = (folder_alias or "").strip().lower()
        if not alias or alias == "all" or ".." in alias or "/" in alias or "\\" in alias or ":" in alias:
            return False, "Please name an approved folder like Downloads, Documents, Desktop, or Adam, sir."

        target_dirs = cls._resolve_search_directories(alias)
        if not target_dirs:
            return False, f"I don't have access to a '{alias}' folder in your approved directories, sir."

        target = target_dirs[0]
        if not target.exists() or not target.is_dir() or _is_reparse_point(target):
            return False, f"I couldn't safely open the '{alias}' folder, sir."

        _, explorer_exe, err = resolve_allowed_executable("explorer")
        if err or not explorer_exe:
            return False, err or "I couldn't find File Explorer on this laptop, sir."

        # Refuse opening a folder onto a hidden/isolated desktop (or if desktop identity can't be verified)
        on_interactive, desktop_status = _is_on_interactive_desktop()
        if not on_interactive:
            return False, _desktop_isolation_message(f"your {target.name} folder", desktop_status)

        try:
            resolved_dir = str(target.resolve(strict=True))
            existing_hwnds = _list_explorer_hwnds()
            subprocess.Popen([explorer_exe, resolved_dir], shell=False)
        except Exception as e:
            safe_err = sanitize_error_message(e, fallback="Couldn't open that folder.")
            return False, f"Couldn't open your {target.name} folder, sir. {safe_err}"

        hwnd, reused_existing = _wait_for_explorer_folder(target.name, existing_hwnds, timeout_seconds=3.5)
        if hwnd is None:
            return False, f"I tried opening your {target.name} folder, sir, but I couldn't verify its window appeared."

        has_focus, focus_detail = bring_window_to_foreground(hwnd)
        verb = f"Your {target.name} folder's" if reused_existing else f"I've opened your {target.name} folder"
        if has_focus:
            return True, (
                f"{verb} in front of you, sir." if reused_existing else f"{verb}, sir."
            )
        if focus_detail == "no_foreground_window":
            return True, f"{verb}, sir, though I couldn't confirm it has focus."
        other_app = focus_detail.replace("focus_held_by_", "").strip()
        if other_app and focus_detail.startswith("focus_held_by_"):
            return True, f"{verb}, sir, though Windows kept focus on {other_app}."
        return True, f"{verb}, sir, though I couldn't bring it into focus."

    @classmethod
    def find_and_open_file(cls, query: str, *, confirmed: bool = False) -> Tuple[bool, str]:
        """
        Searches configured allowed directories for a safe file matching query and opens it.
        Enforces:
        - Workstation lock and permission checks.
        - Extension allowlist / explicit executable & script blocklist.
        - Symlink, junction, and path traversal containment.
        - Max depth, max files scanned, and search timeout.
        """
        allowed, status, reason = PermissionsManager.check_grant(
            "file_search",
            action_name="find_file",
            confirmed=confirmed,
            workstation_locked=is_workstation_locked(),
        )
        if not allowed:
            return False, reason

        clean_query = query.strip()
        if not clean_query:
            return False, "No filename specified to open, sir."
        if ".." in clean_query or "/" in clean_query or "\\" in clean_query or ":" in clean_query:
            return False, "Please provide a simple filename without path characters, sir."

        lower_query = clean_query.lower()
        allowed_dirs = PermissionsManager.get_allowed_directories()
        start_time = time.monotonic()
        files_scanned = 0
        matched_safe_path: Optional[Path] = None
        blocked_match_name: Optional[str] = None
        timed_out = False

        for base_dir in allowed_dirs:
            if not base_dir.exists() or _is_reparse_point(base_dir):
                continue
            try:
                base_resolved = base_dir.resolve(strict=True)
            except OSError:
                continue

            base_depth = len(base_resolved.parts)
            try:
                for root, dirs, files in os.walk(base_resolved, followlinks=False):
                    if (time.monotonic() - start_time) > _FILE_SEARCH_TIMEOUT_SEC or files_scanned >= _FILE_SEARCH_MAX_FILES:
                        timed_out = True
                        break

                    root_path = Path(root)
                    # Prune symlinks, junctions, and directories beyond max depth
                    current_depth = len(root_path.parts) - base_depth
                    if current_depth >= _FILE_SEARCH_MAX_DEPTH:
                        dirs[:] = []
                    else:
                        dirs[:] = [
                            d for d in dirs
                            if d not in (".git", ".venv", "node_modules", "__pycache__")
                            and not _is_reparse_point(root_path / d)
                        ]

                    for filename in files:
                        files_scanned += 1
                        if files_scanned > _FILE_SEARCH_MAX_FILES or (time.monotonic() - start_time) > _FILE_SEARCH_TIMEOUT_SEC:
                            timed_out = True
                            break
                        if lower_query not in filename.lower():
                            continue

                        candidate = root_path / filename
                        if _is_reparse_point(candidate):
                            continue
                        try:
                            resolved_file = candidate.resolve(strict=True)
                            if not resolved_file.is_relative_to(base_resolved):
                                continue
                            st = os.lstat(resolved_file)
                            if not stat.S_ISREG(st.st_mode):
                                continue
                        except (OSError, ValueError):
                            continue

                        ext = resolved_file.suffix.lower()
                        if ext in BLOCKED_FILE_EXTENSIONS:
                            blocked_match_name = resolved_file.name
                            continue
                        if ext not in SAFE_FILE_EXTENSIONS:
                            blocked_match_name = resolved_file.name
                            continue

                        matched_safe_path = resolved_file
                        break

                    if matched_safe_path or timed_out:
                        break
            except Exception:
                continue
            if matched_safe_path or timed_out:
                break

        if not matched_safe_path:
            if blocked_match_name:
                return False, f"I found '{blocked_match_name}', sir, but I'm blocking it because that file type isn't approved to open automatically."
            if timed_out:
                return False, f"I couldn't find a safe file matching '{clean_query}' before the search limit was reached, sir."
            return False, f"I couldn't find any file matching '{clean_query}' in your allowed folders, sir."

        try:
            os.startfile(str(matched_safe_path))
            return True, f"I've opened {matched_safe_path.name} for you, sir."
        except Exception as e:
            safe_err = sanitize_error_message(e, fallback="Windows couldn't open the file.")
            return False, f"Found {matched_safe_path.name}, but couldn't open it, sir. {safe_err}"

    @classmethod
    def execute_structured_action(
        cls,
        action_name: str,
        parameters: Dict[str, Any],
        *,
        confirmed: bool = False,
    ) -> Tuple[bool, str]:
        """
        Executes a structured tool action with Pydantic validation and central permission checks.
        NO silent defaults for missing/invalid parameters.
        """
        if not isinstance(action_name, str) or not action_name.strip():
            return False, "No tool action name was provided, sir."
        if not isinstance(parameters, dict):
            return False, "Tool parameters were invalid, sir."

        act = action_name.strip().lower()

        # Central sensitive action check (LLM-generated calls cannot bypass safety gates)
        allowed, status, reason = PermissionsManager.check_grant(
            "",
            action_name=act,
            confirmed=confirmed,
            workstation_locked=False,  # per-tool check handles lock status + grant
        )
        if not allowed:
            return False, reason

        try:
            if act in ("launch_app", "open_app", "open"):
                raw_target = parameters.get("app_name") or parameters.get("app") or parameters.get("target")
                args = LaunchAppArgs(app_name=str(raw_target) if raw_target is not None else "")
                return cls.launch_app(args.app_name, confirmed=confirmed)

            elif act in ("set_volume", "volume"):
                raw_pct = parameters.get("percent")
                if raw_pct is None:
                    raw_pct = parameters.get("volume")
                if raw_pct is None:
                    return False, "Please tell me what volume percentage you'd like, sir."
                args = SetVolumeArgs(percent=int(raw_pct))
                return cls.set_volume(args.percent, confirmed=confirmed)

            elif act in ("mute", "mute_audio"):
                return cls.mute_volume(True, confirmed=confirmed)

            elif act in ("unmute", "unmute_audio"):
                return cls.mute_volume(False, confirmed=confirmed)

            elif act in ("find_file", "open_file", "search_file"):
                raw_q = parameters.get("query") or parameters.get("file_name") or parameters.get("filename")
                args = FindFileArgs(query=str(raw_q) if raw_q is not None else "")
                return cls.find_and_open_file(args.query, confirmed=confirmed)

            else:
                return False, f"I don't recognize the action '{act}', sir."
        except (ValidationError, ValueError, TypeError):
            return False, "The parameters for that action weren't valid, sir."

    # -------------------------------------------------------------------------
    # Phase 3B — Window, Clipboard, OS Status, Media, Lock, and URL Controls
    # -------------------------------------------------------------------------

    @classmethod
    def list_windows(cls, *, confirmed: bool = False) -> Dict[str, Any]:
        """Lists visible or minimized top-level windows on the current desktop (max 20)."""
        allowed, status, reason = PermissionsManager.check_grant(
            "window_control",
            action_name="list_windows",
            confirmed=confirmed,
            workstation_locked=is_workstation_locked(),
        )
        if not allowed:
            return {"success": False, "status": status, "error": reason, "spoken_summary": reason, "windows": []}

        fg_hwnd = 0
        try:
            fg_hwnd = int(win32gui.GetForegroundWindow() or 0)
        except Exception:
            fg_hwnd = 0

        windows: List[Dict[str, Any]] = []

        def _cb(hwnd, _extra):
            if len(windows) >= _MAX_LISTED_WINDOWS:
                return
            try:
                if not win32gui.IsWindow(hwnd):
                    return
                if not (win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd)):
                    return
                title = win32gui.GetWindowText(hwnd).strip()
                if not title:
                    return
                cls_name = win32gui.GetClassName(hwnd).strip()
                windows.append({
                    "hwnd": int(hwnd),
                    "title": title[:100],
                    "class_name": cls_name[:64],
                    "minimized": bool(win32gui.IsIconic(hwnd)),
                    "focused": bool(fg_hwnd and hwnd == fg_hwnd),
                })
            except Exception:
                pass

        try:
            win32gui.EnumWindows(_cb, None)
        except Exception as e:
            safe_err = sanitize_error_message(e, fallback="Couldn't enumerate open windows.")
            return {
                "success": False,
                "status": "error",
                "error": safe_err,
                "spoken_summary": f"Couldn't list open windows, sir. {safe_err}",
                "windows": [],
            }

        if not windows:
            return {
                "success": True,
                "status": "success",
                "count": 0,
                "windows": [],
                "spoken_summary": "I don't see any open windows right now, sir.",
            }

        preview = ", ".join(w["title"] for w in windows[:5])
        summary = f"There are {len(windows)} open windows, including {preview}, sir."
        return {
            "success": True,
            "status": "success",
            "count": len(windows),
            "windows": windows,
            "spoken_summary": summary,
        }

    @classmethod
    def window_control(cls, target: str, action: str, *, confirmed: bool = False) -> Dict[str, Any]:
        """Controls an open window safely (focus/switch/minimize/maximize/restore/close via WM_CLOSE)."""
        try:
            validated = WindowControlArgs(target=target, action=action)
        except ValidationError as exc:
            err_msg = exc.errors()[0].get("msg", "Invalid window control arguments.") if exc.errors() else "Invalid arguments."
            return {"success": False, "status": "error", "error": err_msg, "spoken_summary": f"I couldn't run that window command, sir. {err_msg}"}

        requires_confirm = validated.action == "close"
        allowed, status, reason = PermissionsManager.check_grant(
            "window_control",
            action_name=f"window_control_{validated.action}",
            requires_confirmation=requires_confirm,
            confirmed=confirmed,
            workstation_locked=is_workstation_locked(),
        )
        if not allowed:
            return {"success": False, "status": status, "error": reason, "spoken_summary": reason}

        hwnd = find_window(validated.target, include_input_desktop=False)
        if hwnd is None or not win32gui.IsWindow(hwnd):
            msg = f"I couldn't find an open window matching '{validated.target}', sir."
            return {"success": False, "status": "error", "error": msg, "spoken_summary": msg}

        try:
            win_title = win32gui.GetWindowText(hwnd).strip() or validated.target
        except Exception:
            win_title = validated.target

        act = validated.action
        try:
            if act in ("focus", "switch"):
                has_focus, detail = bring_window_to_foreground(hwnd)
                if has_focus:
                    return {
                        "success": True,
                        "status": "success",
                        "window": win_title,
                        "action": act,
                        "verified": True,
                        "spoken_summary": f"I've switched to {win_title}, sir.",
                    }
                msg = f"I tried switching to {win_title}, sir, though Windows didn't confirm focus ({detail})."
                return {"success": False, "status": "error", "window": win_title, "action": act, "verified": False, "error": detail, "spoken_summary": msg}

            if act == "minimize":
                win32gui.ShowWindow(hwnd, win32con.SW_MINIMIZE)
                deadline = time.monotonic() + 1.0
                while time.monotonic() < deadline:
                    if win32gui.IsIconic(hwnd):
                        return {"success": True, "status": "success", "window": win_title, "action": act, "verified": True, "spoken_summary": f"I've minimized {win_title}, sir."}
                    time.sleep(0.05)
                msg = f"I asked Windows to minimize {win_title}, sir, but couldn't verify it minimized."
                return {"success": False, "status": "error", "window": win_title, "action": act, "verified": False, "error": msg, "spoken_summary": msg}

            if act == "maximize":
                win32gui.ShowWindow(hwnd, win32con.SW_MAXIMIZE)
                deadline = time.monotonic() + 1.0
                while time.monotonic() < deadline:
                    if bool(ctypes.windll.user32.IsZoomed(hwnd)):
                        return {"success": True, "status": "success", "window": win_title, "action": act, "verified": True, "spoken_summary": f"I've maximized {win_title}, sir."}
                    time.sleep(0.05)
                msg = f"I asked Windows to maximize {win_title}, sir, but couldn't verify it maximized."
                return {"success": False, "status": "error", "window": win_title, "action": act, "verified": False, "error": msg, "spoken_summary": msg}

            if act == "restore":
                win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
                deadline = time.monotonic() + 1.0
                while time.monotonic() < deadline:
                    if not win32gui.IsIconic(hwnd):
                        return {"success": True, "status": "success", "window": win_title, "action": act, "verified": True, "spoken_summary": f"I've restored {win_title}, sir."}
                    time.sleep(0.05)
                msg = f"I asked Windows to restore {win_title}, sir, but couldn't verify it restored."
                return {"success": False, "status": "error", "window": win_title, "action": act, "verified": False, "error": msg, "spoken_summary": msg}

            if act == "close":
                # Graceful WM_CLOSE only (never TerminateProcess / force kill)
                win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    if not win32gui.IsWindow(hwnd):
                        return {"success": True, "status": "success", "window": win_title, "action": act, "verified": True, "spoken_summary": f"I've closed {win_title}, sir."}
                    time.sleep(0.1)
                msg = f"I asked {win_title} to close gracefully, sir, but it's still open (it may have unsaved changes)."
                return {"success": False, "status": "error", "window": win_title, "action": act, "verified": False, "error": msg, "spoken_summary": msg}

        except Exception as e:
            safe_err = sanitize_error_message(e, fallback="Window operation failed.")
            return {"success": False, "status": "error", "error": safe_err, "spoken_summary": f"Couldn't {act} {win_title}, sir. {safe_err}"}

        return {"success": False, "status": "error", "error": "Unsupported action.", "spoken_summary": "Unsupported window action, sir."}

    @classmethod
    def _open_clipboard_with_retry(cls, retries: int = 3, delay: float = 0.05) -> bool:
        for _ in range(max(1, retries)):
            try:
                win32clipboard.OpenClipboard()
                return True
            except Exception:
                time.sleep(delay)
        return False

    @classmethod
    def read_clipboard(cls, *, confirmed: bool = False) -> Dict[str, Any]:
        """Reads CF_UNICODETEXT from the Windows clipboard (size-capped, marked untrusted)."""
        allowed, status, reason = PermissionsManager.check_grant(
            "clipboard_access",
            action_name="read_clipboard",
            confirmed=confirmed,
            workstation_locked=is_workstation_locked(),
        )
        if not allowed:
            return {"success": False, "status": status, "error": reason, "spoken_summary": reason}

        if not cls._open_clipboard_with_retry():
            msg = "I couldn't open the clipboard right now, sir; another app may be using it."
            return {"success": False, "status": "error", "error": msg, "spoken_summary": msg}

        try:
            if not win32clipboard.IsClipboardFormatAvailable(win32con.CF_UNICODETEXT):
                return {
                    "success": True,
                    "status": "success",
                    "text": "",
                    "truncated": False,
                    "length": 0,
                    "spoken_summary": "Your clipboard doesn't contain any text right now, sir.",
                }
            raw = win32clipboard.GetClipboardData(win32con.CF_UNICODETEXT)
            text = str(raw or "")
            truncated = len(text) > _CLIPBOARD_MAX_CHARS
            if truncated:
                text = text[:_CLIPBOARD_MAX_CHARS]
            summary = (
                f"I read {len(text)} characters from your clipboard, sir"
                + (" (truncated to safety limit)." if truncated else ".")
            )
            return {
                "success": True,
                "status": "success",
                "text": text,
                "truncated": truncated,
                "length": len(text),
                "spoken_summary": summary,
            }
        except Exception as e:
            safe_err = sanitize_error_message(e, fallback="Couldn't read clipboard.")
            return {"success": False, "status": "error", "error": safe_err, "spoken_summary": f"Couldn't read your clipboard, sir. {safe_err}"}
        finally:
            try:
                win32clipboard.CloseClipboard()
            except Exception:
                pass

    @classmethod
    def write_clipboard(cls, text: str, *, confirmed: bool = False) -> Dict[str, Any]:
        """Writes validated text to the Windows clipboard and reads it back to verify."""
        allowed, status, reason = PermissionsManager.check_grant(
            "clipboard_access",
            action_name="write_clipboard",
            confirmed=confirmed,
            workstation_locked=is_workstation_locked(),
        )
        if not allowed:
            return {"success": False, "status": status, "error": reason, "spoken_summary": reason}

        try:
            validated = WriteClipboardArgs(text=text)
        except ValidationError as exc:
            err_msg = exc.errors()[0].get("msg", "Invalid clipboard text.") if exc.errors() else "Invalid clipboard text."
            return {"success": False, "status": "error", "error": err_msg, "spoken_summary": f"I couldn't copy that text, sir. {err_msg}"}

        if not cls._open_clipboard_with_retry():
            msg = "I couldn't access the clipboard right now, sir; another app may be using it."
            return {"success": False, "status": "error", "error": msg, "spoken_summary": msg}

        try:
            win32clipboard.EmptyClipboard()
            win32clipboard.SetClipboardData(win32con.CF_UNICODETEXT, validated.text)
            verify = win32clipboard.GetClipboardData(win32con.CF_UNICODETEXT)
            if str(verify) != validated.text:
                msg = "I wrote to the clipboard, sir, but verification didn't match."
                return {"success": False, "status": "error", "verified": False, "error": msg, "spoken_summary": msg}
            return {
                "success": True,
                "status": "success",
                "verified": True,
                "length": len(validated.text),
                "spoken_summary": f"I've copied {len(validated.text)} characters to your clipboard, sir.",
            }
        except Exception as e:
            safe_err = sanitize_error_message(e, fallback="Couldn't write to clipboard.")
            return {"success": False, "status": "error", "error": safe_err, "spoken_summary": f"Couldn't write to your clipboard, sir. {safe_err}"}
        finally:
            try:
                win32clipboard.CloseClipboard()
            except Exception:
                pass

    @classmethod
    def get_battery_and_disk_status(cls) -> Dict[str, Any]:
        """Reads safe aggregate battery and system-drive disk usage via psutil."""
        data: Dict[str, Any] = {}
        parts: List[str] = []

        try:
            batt = psutil.sensors_battery()
            if batt is None:
                data["battery_available"] = False
                parts.append("No battery detected.")
            else:
                pct = round(float(batt.percent), 1)
                plugged = bool(batt.power_plugged)
                secs_left = None if (batt.secsleft in (None, psutil.POWER_TIME_UNKNOWN, psutil.POWER_TIME_UNLIMITED) or batt.secsleft < 0) else int(batt.secsleft)
                data.update({
                    "battery_available": True,
                    "battery_percent": pct,
                    "power_plugged": plugged,
                    "battery_seconds_left": secs_left,
                })
                charge_state = "plugged in" if plugged else "on battery"
                parts.append(f"Battery is at {pct:.0f}% ({charge_state}).")
        except Exception:
            data["battery_error"] = "Unable to read battery status."
            parts.append("Couldn't read battery status.")

        try:
            drive = Path.home().anchor or "C:\\"
            du = psutil.disk_usage(drive)
            total_gb = round(float(du.total) / (1024 ** 3), 2)
            used_gb = round(float(du.used) / (1024 ** 3), 2)
            free_gb = round(float(du.free) / (1024 ** 3), 2)
            disk_pct = round(float(du.percent), 1)
            data.update({
                "disk_drive": drive,
                "disk_percent": disk_pct,
                "disk_used_gb": used_gb,
                "disk_total_gb": total_gb,
                "disk_free_gb": free_gb,
            })
            parts.append(f"Drive {drive} is {disk_pct:.1f}% full ({free_gb:.2f} GB free of {total_gb:.2f} GB).")
        except Exception:
            data["disk_error"] = "Unable to read disk usage."
            parts.append("Couldn't read disk usage.")

        ok = ("battery_error" not in data) or ("disk_error" not in data)
        summary = " ".join(parts) + " sir." if parts else "Couldn't read battery or disk status, sir."
        if parts and summary.endswith(". sir."):
            summary = summary[:-6] + ", sir."
        return {"success": ok, "status": "success" if ok else "error", **data, "spoken_summary": summary}

    @classmethod
    def media_control(cls, action: str, *, confirmed: bool = False) -> Dict[str, Any]:
        """Sends a Windows virtual media key (play_pause, next, previous)."""
        try:
            validated = MediaControlArgs(action=action)
        except ValidationError as exc:
            err_msg = exc.errors()[0].get("msg", "Invalid media action.") if exc.errors() else "Invalid media action."
            return {"success": False, "status": "error", "error": err_msg, "spoken_summary": f"I couldn't run that media command, sir. {err_msg}"}

        allowed, status, reason = PermissionsManager.check_grant(
            "media_control",
            action_name="media_control",
            confirmed=confirmed,
            workstation_locked=is_workstation_locked(),
        )
        if not allowed:
            return {"success": False, "status": status, "error": reason, "spoken_summary": reason}

        vk_map = {
            "play_pause": (0xB3, "play/pause"),
            "next": (0xB0, "next track"),
            "previous": (0xB1, "previous track"),
        }
        vk_code, label = vk_map[validated.action]
        try:
            user32 = ctypes.windll.user32
            user32.keybd_event(vk_code, 0, 0, 0)
            user32.keybd_event(vk_code, 0, 0x0002, 0)
            return {
                "success": True,
                "status": "success",
                "action": validated.action,
                "key_sent": True,
                "spoken_summary": f"I sent the {label} media key, sir.",
            }
        except Exception as e:
            safe_err = sanitize_error_message(e, fallback="Couldn't send media key.")
            return {"success": False, "status": "error", "error": safe_err, "spoken_summary": f"Couldn't send the {label} media key, sir. {safe_err}"}

    @classmethod
    def lock_workstation(cls, *, confirmed: bool = False) -> Dict[str, Any]:
        """Locks the Windows workstation (requires workstation_control grant AND confirmation)."""
        allowed, status, reason = PermissionsManager.check_grant(
            "workstation_control",
            action_name="lock_workstation",
            requires_confirmation=True,
            confirmed=confirmed,
            workstation_locked=False,
        )
        if not allowed:
            return {"success": False, "status": status, "error": reason, "spoken_summary": reason}

        try:
            ok = bool(ctypes.windll.user32.LockWorkStation())
            if not ok:
                msg = "Windows rejected the request to lock the workstation, sir."
                return {"success": False, "status": "error", "verified": False, "error": msg, "spoken_summary": msg}
            deadline = time.monotonic() + 1.0
            locked_verified = False
            while time.monotonic() < deadline:
                if is_workstation_locked():
                    locked_verified = True
                    break
                time.sleep(0.1)
            if locked_verified:
                return {"success": True, "status": "success", "verified": True, "spoken_summary": "Your workstation is locked, sir."}
            return {
                "success": False,
                "status": "error",
                "verified": False,
                "error": "Lock requested but lock state could not be verified.",
                "spoken_summary": "I requested a workstation lock, sir, but couldn't verify it engaged.",
            }
        except Exception as e:
            safe_err = sanitize_error_message(e, fallback="Couldn't lock workstation.")
            return {"success": False, "status": "error", "error": safe_err, "spoken_summary": f"Couldn't lock your workstation, sir. {safe_err}"}

    @classmethod
    def open_url(cls, url: str, *, confirmed: bool = False) -> Dict[str, Any]:
        """Opens a validated http:// or https:// URL in the default browser."""
        allowed, status, reason = PermissionsManager.check_grant(
            "open_urls",
            action_name="open_url",
            confirmed=confirmed,
            workstation_locked=is_workstation_locked(),
        )
        if not allowed:
            return {"success": False, "status": status, "error": reason, "spoken_summary": reason}

        try:
            validated = OpenUrlArgs(url=url)
        except ValidationError as exc:
            err_msg = exc.errors()[0].get("msg", "Invalid URL.") if exc.errors() else "Invalid URL."
            return {"success": False, "status": "error", "error": err_msg, "spoken_summary": f"I couldn't open that URL, sir. {err_msg}"}

        raw_url = validated.url.strip()
        if _URL_CTRL_RE.search(raw_url):
            msg = "URL must not contain whitespace or control characters, sir."
            return {"success": False, "status": "error", "error": msg, "spoken_summary": msg}

        parsed = urlparse(raw_url)
        if parsed.scheme.lower() not in ("http", "https"):
            msg = "Only http and https URLs are allowed, sir."
            return {"success": False, "status": "error", "error": msg, "spoken_summary": msg}
        if not parsed.hostname:
            msg = "That URL is missing a valid host name, sir."
            return {"success": False, "status": "error", "error": msg, "spoken_summary": msg}
        if parsed.username is not None or parsed.password is not None:
            msg = "URLs with embedded credentials aren't allowed, sir."
            return {"success": False, "status": "error", "error": msg, "spoken_summary": msg}

        try:
            opened = bool(webbrowser.open(raw_url, new=2))
            if not opened:
                msg = f"I couldn't ask your browser to open {parsed.hostname}, sir."
                return {"success": False, "status": "error", "url": raw_url, "error": msg, "spoken_summary": msg}
            return {
                "success": True,
                "status": "success",
                "host": parsed.hostname,
                "browser_requested": True,
                "spoken_summary": f"I asked your default browser to open {parsed.hostname}, sir.",
            }
        except Exception as e:
            safe_err = sanitize_error_message(e, fallback="Browser launch failed.")
            return {"success": False, "status": "error", "error": safe_err, "spoken_summary": f"Couldn't open {parsed.hostname}, sir. {safe_err}"}


def extract_structured_action(text: str) -> Optional[Tuple[str, Dict[str, Any], str, str]]:
    """
    Detects if model output contains a structured action payload (e.g. JSON tool call).
    Returns (action_name, parameters, user_facing_preamble, raw_json_str) if found,
    or None if the text is pure conversational language.
    Does NOT use keyword filtering so questions like 'What are parameters in Python?' pass through intact.
    """
    if not text or "{" not in text:
        return None

    start_indices = [m.start() for m in re.finditer(r"\{", text)]
    for start_idx in start_indices:
        depth = 0
        in_string = False
        escape = False
        for i in range(start_idx, len(text)):
            ch = text[i]
            if escape:
                escape = False
                continue
            if ch == '\\':
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if not in_string:
                if ch == '{':
                    depth += 1
                elif ch == '}':
                    depth -= 1
                    if depth == 0:
                        candidate_json = text[start_idx : i + 1]
                        try:
                            parsed = json.loads(candidate_json)
                            if isinstance(parsed, dict):
                                action_name = parsed.get("action") or parsed.get("tool") or parsed.get("command")
                                if action_name and isinstance(action_name, str):
                                    params = parsed.get("parameters") or parsed.get("args") or parsed.get("arguments") or {}
                                    if not isinstance(params, dict):
                                        params = {}
                                    preamble = text[:start_idx].strip()
                                    preamble = re.sub(r"```(?:json)?\s*$", "", preamble).strip()
                                    return action_name, params, preamble, candidate_json
                        except Exception:
                            pass
                        break

    return None


def clean_text_for_speech(text: str) -> str:
    """
    Cleans markdown formatting and stray code symbols for natural audio speech synthesis.
    Preserves normal language, punctuation, and wording.
    """
    if not text:
        return ""
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    cleaned = re.sub(r"^#{1,6}\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\*{1,3}([^*]+)\*{1,3}", r"\1", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"```[a-zA-Z]*", "", cleaned)
    cleaned = re.sub(r"^[\s*\-•]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


_NON_APP_OPEN_PREFIXES = (
    "file ", "document ", "folder ", "email ", "mail ", "inbox ",
    "calendar ", "schedule ", "notion ", "page ", "website ", "webpage ",
    "http://", "https://", "www.",
)


def dispatch_desktop_command(text: str) -> Optional[Tuple[bool, str]]:
    """
    Fast-path regex parser for routine desktop commands.
    Both typed and spoken requests can route through this exact handler.
    Returns (success, response_message) if recognized as a desktop command,
    or None if the message should pass through to conversational AI / tool calling.
    """
    original_lower = text.strip().lower()

    # 1. Central safety check for sensitive / consequential actions
    if PermissionsManager.is_sensitive_action(original_lower):
        msg = "That action needs your confirmation, sir. Permanent deletions, messages, or purchases won't run automatically."
        DiagnosticTracker.get_instance().record_event(
            "ACTION_BLOCKED",
            "Sensitive command blocked pending confirmation.",
            recognized_words=text,
            action_route="Safety Guard",
            result=msg,
        )
        return (False, msg)

    # 2. Normalize text: remove "Adam,", "Hey Adam,", "Please", etc.
    norm = normalize_command_text(text)
    lower = norm.lower().strip()

    # 3a. Open approved folder (e.g. "Open folder Downloads", "Open my Downloads folder")
    folder_match = re.search(r"^open\s+(?:the\s+|my\s+)?folder\s+(.+)$", lower)
    if not folder_match:
        folder_match = re.search(r"^open\s+(?:the\s+|my\s+)?(downloads|documents|desktop|adam)(?:\s+folder)?$", lower)
    if folder_match:
        folder_target = folder_match.group(1).strip()
        res = DesktopTools.open_folder(folder_target)
        DiagnosticTracker.get_instance().record_event(
            "ACTION_SELECTED",
            f"Desktop Tool (open_folder: {folder_target})",
            recognized_words=text,
            action_route="Desktop Tool (open_folder)",
            result=res[1],
        )
        return res

    # 3b. Read-only file search ("Find file X", "Search for file X", "Locate document X")
    # MUST run BEFORE generic "open <app>" and MUST NOT open files!
    search_file_match = re.search(r"^(?:find|search(?:\s+for)?|locate)\s+(?:the\s+|my\s+)?(?:file|document)\s+(.+)$", lower)
    if search_file_match:
        file_query = search_file_match.group(1).strip()
        s_res = DesktopTools.search_files(folder="all", query=file_query)
        res = (bool(s_res.get("success", False)), str(s_res.get("spoken_summary", "Done, sir.")))
        DiagnosticTracker.get_instance().record_event(
            "ACTION_SELECTED",
            "Desktop Tool (search_files)",
            recognized_words=text,
            action_route="Desktop Tool (search_files)",
            result=res[1],
        )
        return res

    # 3c. Explicit file open ("Open file X", "Open document X")
    open_file_match = re.search(r"^open\s+(?:the\s+|my\s+)?(?:file|document)\s+(.+)$", lower)
    if open_file_match:
        file_query = open_file_match.group(1).strip()
        res = DesktopTools.find_and_open_file(file_query)
        DiagnosticTracker.get_instance().record_event(
            "ACTION_SELECTED",
            "Desktop Tool (find_file)",
            recognized_words=text,
            action_route="Desktop Tool (find_file)",
            result=res[1],
        )
        return res

    # 4. Volume Control (e.g. "Set volume to 50%", "Turn volume to 80", "Volume 40", "Mute")
    vol_match = re.search(r"^(?:set\s+|turn\s+)?volume\s+(?:to\s+)?(\d{1,3})\s*(?:%|percent)?$", lower)
    if vol_match:
        val = int(vol_match.group(1))
        res = DesktopTools.set_volume(val)
        DiagnosticTracker.get_instance().record_event(
            "ACTION_SELECTED",
            f"Desktop Tool (set_volume: {val}%)",
            recognized_words=text,
            action_route=f"Desktop Tool (set_volume: {val}%)",
            result=res[1],
        )
        return res

    if re.search(r"^(?:mute|mute\s+audio|mute\s+volume|silence\s+audio)$", lower):
        res = DesktopTools.mute_volume(True)
        DiagnosticTracker.get_instance().record_event(
            "ACTION_SELECTED", "Desktop Tool (mute)", recognized_words=text, action_route="Desktop Tool (mute)", result=res[1]
        )
        return res

    if re.search(r"^(?:unmute|unmute\s+audio|unmute\s+volume)$", lower):
        res = DesktopTools.mute_volume(False)
        DiagnosticTracker.get_instance().record_event(
            "ACTION_SELECTED", "Desktop Tool (unmute)", recognized_words=text, action_route="Desktop Tool (unmute)", result=res[1]
        )
        return res

    # 5. Direct App Launching (strict allowlist; ignores non-app intents so LLM handles them)
    app_match = re.search(r"^(?:open|launch|start|run|bring\s+up)\s+(.+?)(?:\s+for\s+me|\s+please)?$", lower)
    if app_match:
        raw_target = app_match.group(1).strip()
        if raw_target.startswith(_NON_APP_OPEN_PREFIXES):
            return None
        if raw_target in APP_MAP:
            res = DesktopTools.launch_app(raw_target)
            DiagnosticTracker.get_instance().record_event(
                "ACTION_SELECTED",
                f"Desktop Tool (launch_app: {raw_target})",
                recognized_words=text,
                action_route=f"Desktop Tool (launch_app: {raw_target})",
                result=res[1],
            )
            return res
        # Unknown app target — let LLM clarify or respond naturally (do not spawn arbitrary executables)
        return None

    # Bare app name (e.g. "notepad" or "calculator")
    if lower in APP_MAP:
        res = DesktopTools.launch_app(lower)
        DiagnosticTracker.get_instance().record_event(
            "ACTION_SELECTED",
            f"Desktop Tool (launch_app: {lower})",
            recognized_words=text,
            action_route=f"Desktop Tool (launch_app: {lower})",
            result=res[1],
        )
        return res

    return None
