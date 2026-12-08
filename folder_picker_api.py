# -*- coding: utf-8 -*-
"""
BSAI 目录选择按钮 · 后端
====================================================================
给 RelayVSR 批量超分节点的 input_folder / output_folder 提供「点按钮 →
弹 Windows 资源管理器原生文件夹对话框 → 回填路径」的能力。

为什么放后端: 浏览器端 showDirectoryPicker() 只给 FileSystemHandle,
拿不到绝对路径, 而这两个参数需要的是能直接交给 os.listdir 的绝对路径。
ComfyUI 就跑在本机, 所以由 Python 侧调起原生对话框最直接。

实现: 用 PowerShell(优先 pwsh 7 的新版 IFileDialog, 退到 Windows PowerShell
5.1 的 FolderBrowserDialog)在独立进程里弹框, 结果写进临时 JSON 文件再由
Python 读回 —— 不走 stdout, 彻底避开中文路径在控制台代码页(936/UTF-8)上
的乱码问题。请求期间用 asyncio.to_thread 让出事件循环, 不卡 ComfyUI。

只用标准库 + aiohttp(ComfyUI 自带), 不引入新依赖。
"""

import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time

try:  # aiohttp 由 ComfyUI 提供; 单独 import 本模块做单测时允许缺失
    from aiohttp import web
except Exception:  # pragma: no cover
    web = None

_DIALOG_LOCK = threading.Lock()

# PowerShell 脚本: 只用环境变量传参, 避免任何引号/中文转义问题。
# 主路径是 shell32 的 IFileOpenDialog(带 FOS_PICKFOLDERS = 资源管理器同款文件夹
# 选择器, Win7+ 都有); 万一 COM 互操作出问题, 自动退到 WinForms 的
# FolderBrowserDialog, 保证按钮在任何 Windows 上都点了有反应。
_PS_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
$outFile = $env:BSAI_PICK_OUT
$title   = $env:BSAI_PICK_TITLE
$initial = $env:BSAI_PICK_INITIAL
if ([string]::IsNullOrWhiteSpace($title)) { $title = '选择文件夹' }

$ok = $false
$path = ''
$backend = 'none'
$err = ''

$cs = @'
using System;
using System.Runtime.InteropServices;

[ComImport, Guid("DC1C5A9C-E88A-4dde-A5A1-60F82A20AEF7"), ClassInterface(ClassInterfaceType.None)]
public class FileOpenDialogCom { }

[ComImport, Guid("42f85136-db7e-439c-85f1-e4075d135fc8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface IFileDialog {
    [PreserveSig] int Show(IntPtr hwndOwner);
    void SetFileTypes(uint cFileTypes, IntPtr rgFilterSpec);
    void SetFileTypeIndex(uint iFileType);
    void GetFileTypeIndex(out uint piFileType);
    void Advise(IntPtr pfde, out uint pdwCookie);
    void Unadvise(uint dwCookie);
    void SetOptions(uint fos);
    void GetOptions(out uint pfos);
    void SetDefaultFolder(IShellItem psi);
    void SetFolder(IShellItem psi);
    void GetFolder(out IShellItem ppsi);
    void GetCurrentSelection(out IShellItem ppsi);
    void SetFileName([MarshalAs(UnmanagedType.LPWStr)] string pszName);
    void GetFileName([MarshalAs(UnmanagedType.LPWStr)] out string pszName);
    void SetTitle([MarshalAs(UnmanagedType.LPWStr)] string pszTitle);
    void SetOkButtonLabel([MarshalAs(UnmanagedType.LPWStr)] string pszText);
    void SetFileNameLabel([MarshalAs(UnmanagedType.LPWStr)] string pszLabel);
    void GetResult(out IShellItem ppsi);
    void AddPlace(IShellItem psi, int fdap);
    void SetDefaultExtension([MarshalAs(UnmanagedType.LPWStr)] string pszDefaultExtension);
    void Close(int hr);
    void SetClientGuid(ref Guid guid);
    void ClearClientData();
    void SetFilter(IntPtr pFilter);
}

[ComImport, Guid("43826d1e-e718-42ee-bc55-a1e261c37bfe"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface IShellItem {
    void BindToHandler(IntPtr pbc, ref Guid bhid, ref Guid riid, out IntPtr ppv);
    void GetParent(out IShellItem ppsi);
    void GetDisplayName(uint sigdnName, out IntPtr ppszName);
    void GetAttributes(uint sfgaoMask, out uint psfgaoAttribs);
    void Compare(IShellItem psi, uint hint, out int piOrder);
}

public static class BsaiPick {
    const uint FOS_PICKFOLDERS   = 0x00000020u;
    const uint FOS_FORCEFILESYSTEM = 0x00000040u;
    const uint FOS_PATHMUSTEXIST = 0x00000800u;
    const uint FOS_NOCHANGEDIR   = 0x00000008u;
    const uint SIGDN_FILESYSPATH = 0x80058000u;

    [DllImport("user32.dll")] static extern IntPtr GetForegroundWindow();

    [DllImport("shell32.dll", CharSet = CharSet.Unicode)]
    static extern int SHCreateItemFromParsingName(string pszPath, IntPtr pbc, ref Guid riid, out IShellItem ppv);

    public static string Pick(string title, string initial, IntPtr owner) {
        IFileDialog dlg = (IFileDialog)(new FileOpenDialogCom());
        try {
            dlg.SetOptions(FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST | FOS_NOCHANGEDIR);
            if (!string.IsNullOrEmpty(title)) dlg.SetTitle(title);
            if (!string.IsNullOrEmpty(initial)) {
                Guid iid = typeof(IShellItem).GUID;
                IShellItem folder;
                if (SHCreateItemFromParsingName(initial, IntPtr.Zero, ref iid, out folder) == 0 && folder != null) {
                    try { dlg.SetFolder(folder); } finally { Marshal.ReleaseComObject(folder); }
                }
            }
            int hr = dlg.Show(owner);
            if (hr != 0) return "";                      // 用户取消 / 关闭
            IShellItem item;
            dlg.GetResult(out item);
            IntPtr psz;
            item.GetDisplayName(SIGDN_FILESYSPATH, out psz);
            string result = (psz == IntPtr.Zero) ? "" : (Marshal.PtrToStringUni(psz) ?? "");
            if (psz != IntPtr.Zero) Marshal.FreeCoTaskMem(psz);
            Marshal.ReleaseComObject(item);
            return result;
        } finally {
            Marshal.ReleaseComObject(dlg);
        }
    }

    public static IntPtr Foreground() { return GetForegroundWindow(); }
}
'@

# 自检钩子: BSAI_PICK_SELFTEST=compile 时只编译互操作代码, 不弹窗
if ($env:BSAI_PICK_SELFTEST -eq 'compile') {
  if (-not ('BsaiPick' -as [type])) { Add-Type -TypeDefinition $cs -Language CSharp }
  [System.IO.File]::WriteAllText($outFile, '{"ok":true,"path":"","backend":"compile-ok"}', (New-Object System.Text.UTF8Encoding($false)))
  exit 0
}

try {
  if (-not ('BsaiPick' -as [type])) { Add-Type -TypeDefinition $cs -Language CSharp }
  $owner = [BsaiPick]::Foreground()
  $r = [BsaiPick]::Pick($title, $initial, $owner)
  if ([string]::IsNullOrEmpty($r)) { $ok = $false; $backend = 'ifiledialog-cancel' }
  else { $ok = $true; $path = $r; $backend = 'ifiledialog' }
} catch {
  $err = [string]$_.Exception.Message
  # 兜底: WinForms 老式文件夹对话框(样式旧, 但一定能弹)
  try {
    Add-Type -AssemblyName System.Windows.Forms
    Add-Type -AssemblyName System.Drawing
    $host_form = New-Object System.Windows.Forms.Form
    $host_form.FormBorderStyle = 'None'
    $host_form.ShowInTaskbar = $false
    $host_form.StartPosition = 'CenterScreen'
    $host_form.Opacity = 0
    $host_form.Size = New-Object System.Drawing.Size(1, 1)
    $host_form.TopMost = $true
    $host_form.Show()
    $dlg = New-Object System.Windows.Forms.FolderBrowserDialog
    $dlg.Description = $title
    try { $dlg.UseDescriptionForTitle = $true } catch { }
    $dlg.ShowNewFolderButton = $true
    if (-not [string]::IsNullOrWhiteSpace($initial) -and (Test-Path -LiteralPath $initial)) {
      $dlg.SelectedPath = $initial
    }
    $res = $dlg.ShowDialog($host_form)
    if ($res -eq [System.Windows.Forms.DialogResult]::OK) { $ok = $true; $path = [string]$dlg.SelectedPath }
    else { $ok = $false }
    $backend = 'winforms'
    try { $host_form.Close() } catch { }
  } catch {
    $err = $err + ' | fallback: ' + [string]$_.Exception.Message
    $backend = 'failed'
  }
}

$payload = [ordered]@{ ok = $ok; path = $path; backend = $backend; error = $err }
$json = $payload | ConvertTo-Json -Compress
[System.IO.File]::WriteAllText($outFile, $json, (New-Object System.Text.UTF8Encoding($false)))
"""


def _ps_exe():
    """系统自带 powershell.exe 最稳(COM 对话框与版本无关); 没有时退到 pwsh。"""
    for name in ("powershell.exe", "powershell", "pwsh.exe", "pwsh"):
        p = shutil.which(name)
        if p:
            return p
    for guess in (r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",):
        if os.path.isfile(guess):
            return guess
    return None


def _resolve_initial(initial, kind):
    """起始目录: 优先用当前已填的路径; 否则 input/output 目录。"""
    raw = str(initial or "").strip().strip('"').strip("'")
    if raw:
        if os.path.isdir(raw):
            return raw
        parent = os.path.dirname(os.path.normpath(raw))
        if parent and os.path.isdir(parent):
            return parent
    try:
        import folder_paths
        root = (folder_paths.get_input_directory() if kind == "input"
                else folder_paths.get_output_directory())
        if root and os.path.isdir(root):
            return root
    except Exception:
        pass
    return os.path.expanduser("~")


def _run_powershell_dialog(exe, initial, title, timeout):
    stamp = f"{os.getpid()}_{int(time.time() * 1000)}"
    out_file = os.path.join(tempfile.gettempdir(), f"bsai_pick_{stamp}.json")
    env = os.environ.copy()
    env.update({
        "BSAI_PICK_OUT": out_file,
        "BSAI_PICK_TITLE": title,
        "BSAI_PICK_INITIAL": initial or "",
    })
    creationflags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
    cmd = [exe, "-NoProfile", "-STA", "-WindowStyle", "Hidden", "-File",
           _write_ps_script()]
    proc = subprocess.run(cmd, env=env, capture_output=True, timeout=timeout,
                          creationflags=creationflags)
    if proc.returncode != 0:
        err = (proc.stderr or b"").decode("utf-8", "replace").strip()
        raise RuntimeError(f"PowerShell 对话框进程异常退出({proc.returncode}): {err[-600:]}")
    try:
        with open(out_file, "r", encoding="utf-8-sig") as fh:
            payload = json.load(fh)
    finally:
        try:
            os.remove(out_file)
        except Exception:
            pass
    if payload.get("ok"):
        path = str(payload.get("path") or "")
        if path and os.path.isdir(path):
            return {"ok": True, "cancelled": False, "path": path,
                    "backend": payload.get("backend") or "unknown"}
        return {"ok": False, "cancelled": True, "path": "",
                "error": "返回路径无效: " + path}
    backend = payload.get("backend") or "unknown"
    if backend == "failed":
        return {"ok": False, "cancelled": False, "path": "",
                "error": payload.get("error") or "对话框调起失败"}
    return {"ok": False, "cancelled": True, "path": "", "backend": backend}


_PS_SCRIPT_PATH = None


def _write_ps_script():
    """把脚本落到临时 .ps1(比 -EncodedCommand 更好排错, 也便于用户自查)。
    每个进程只写一次, 复用同一份。"""
    global _PS_SCRIPT_PATH
    if _PS_SCRIPT_PATH and os.path.isfile(_PS_SCRIPT_PATH):
        return _PS_SCRIPT_PATH
    path = os.path.join(tempfile.gettempdir(), f"bsai_folder_picker_{os.getpid()}.ps1")
    with open(path, "w", encoding="utf-8-sig") as fh:
        fh.write(_PS_SCRIPT)
    _PS_SCRIPT_PATH = path
    return path


def pick_folder_blocking(initial="", title="选择文件夹", kind="input", timeout=900):
    """同步弹框并等待用户选择(阻塞)。同一时间只允许一个对话框。"""
    exe = _ps_exe()
    if not exe:
        raise RuntimeError("系统里找不到 PowerShell, 无法调起文件夹对话框")
    if not _DIALOG_LOCK.acquire(timeout=5):
        raise RuntimeError("已有一个文件夹选择窗口在等待, 请先处理它")
    try:
        return _run_powershell_dialog(exe, _resolve_initial(initial, kind), title, timeout)
    finally:
        _DIALOG_LOCK.release()


def _is_local(request):
    remote = getattr(request, "remote", None)
    if remote in (None, "", "127.0.0.1", "::1", "localhost"):
        return True
    return str(remote).startswith("127.")


def _mount_routes(server_instance):
    """在给定 PromptServer 实例上注册目录选择路由。"""
    if web is None or server_instance is None:
        return False
    routes = getattr(server_instance, "routes", None)
    if routes is None:
        return False

    @routes.get("/bsai/folder-picker/ping")
    async def _bsai_pick_ping(request):
        return web.json_response({
            "ok": True,
            "shell": _ps_exe(),
            "platform": os.name,
        })

    @routes.post("/bsai/folder-picker")
    async def _bsai_pick_folder(request):
        # 只允许本机点按钮; 走 --listen 被远程访问时不给远程开本机对话框
        if not _is_local(request):
            return web.json_response(
                {"ok": False, "error": "目录选择只允许在运行 ComfyUI 的本机上使用"},
                status=403)
        try:
            data = await request.json()
        except Exception:
            data = {}
        if not isinstance(data, dict):
            data = {}
        initial = data.get("initial") or ""
        kind = data.get("kind") or "input"
        title = str(data.get("title") or "选择文件夹")[:120]
        try:
            timeout = float(data.get("timeout") or 900)
        except Exception:
            timeout = 900
        try:
            result = await asyncio.to_thread(
                pick_folder_blocking, initial, title, kind, timeout)
        except Exception as exc:  # 弹框失败要能回到前端提示
            return web.json_response({"ok": False, "error": str(exc)}, status=500)
        return web.json_response(result)

    return True


def register_routes():
    """挂到 ComfyUI 的 aiohttp 路由上。返回 True 表示挂载成功。

    兼容两种宿主时序:
      1. 插件在 PromptServer 构造之后加载(常规): 直接用 PromptServer.instance;
      2. 插件在构造之前被导入/预热(此时 instance 尚未创建): 先把挂载函数登记
         到 instance.__class__ 上, 并包裹 PromptServer.__init__, 等实例创建
         完成后立即回补挂载, 避免路由被静默漏掉。
    """
    if web is None:
        return False
    try:
        from server import PromptServer
    except Exception:
        return False

    instance = getattr(PromptServer, "instance", None)
    if instance is not None:
        return _mount_routes(instance)

    # 实例还没建好: 登记延迟挂载, 并在 __init__ 末尾(即 instance 已赋值、
    # self.routes 已创建)时自动触发。
    late = getattr(PromptServer, "_BSAI_PICKER_LATE", None)
    if late is None:
        late = []
        PromptServer._BSAI_PICKER_LATE = late
        _wrap_init(PromptServer)
    if _mount_routes not in late:
        late.append(_mount_routes)
    return False


def ensure_late_routes():
    """实例已存在时, 立即回补延迟登记的路由(插件晚于宿主加载的兜底)。"""
    try:
        from server import PromptServer
    except Exception:
        return
    instance = getattr(PromptServer, "instance", None)
    if instance is None:
        return
    late = getattr(PromptServer, "_BSAI_PICKER_LATE", None) or []
    for mount in list(late):
        try:
            mount(instance)
        except Exception:
            pass
    PromptServer._BSAI_PICKER_LATE = []


def _wrap_init(PromptServer):
    """包裹 PromptServer.__init__: 构造完成后回补延迟登记的路由。"""
    original_init = PromptServer.__init__

    def _patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        late = getattr(PromptServer, "_BSAI_PICKER_LATE", None) or []
        for mount in list(late):
            try:
                mount(self)
            except Exception:
                pass
        PromptServer._BSAI_PICKER_LATE = []

    PromptServer.__init__ = _patched_init


if __name__ == "__main__":  # 手工自检: python folder_picker_api.py
    print(json.dumps(pick_folder_blocking("", "BSAI 选择文件夹（手工自检）"), ensure_ascii=False))