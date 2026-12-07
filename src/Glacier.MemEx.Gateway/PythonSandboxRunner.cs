using System.Diagnostics;
using System.Text;
using System.Text.Json;

namespace Glacier.MemEx.Gateway;

public sealed record SandboxResult(
    bool Ok,
    bool Blocked,
    bool TimedOut,
    string ErrorType,
    string Stdout,
    string Error,
    double ExecMs,
    double WallMs)
{
    /// <summary>
    /// True ONLY on a clean AssertionError or explicit VIOLATION: signal
    /// (never on syntax/runtime crashes, sandbox blocks, or timeouts — those fail open).
    /// </summary>
    public bool IsCleanCounterexample =>
        !Blocked &&
        !TimedOut &&
        ((!Ok && string.Equals(ErrorType, "AssertionError", StringComparison.Ordinal)) ||
         (Ok && Stdout.Contains("VIOLATION:", StringComparison.Ordinal)));
}

/// <summary>
/// Hardened pure-CPU Python 3 verification sandbox executed in an isolated `-I -S` subprocess
/// with pre-exec static AST auditing, public-only non-module `types.ModuleType` proxies,
/// `_safe_build_class` metaclass/inheritance guards, `sqlite3 ':memory:'` enforcement,
/// Linux `RLIMIT_CPU`/`RLIMIT_AS`, REPL last-expression auto-echo, empty temp dir cleanup,
/// and guaranteed process-tree termination on timeout.
/// </summary>
public sealed class PythonSandboxRunner
{
    public const int MaxCodeChars = 20_000;
    private const int MaxStreamReadChars = 65_536;

    // Embedded pure-CPU sandbox runner executed via `python -I -S -c <script>` (code passed via stdin only).
    private const string SandboxRunnerScript = """
import ast as _ast
import builtins as _real_builtins
import io, json, sys, time, types

try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
except Exception:
    pass

SAFE_MODULES = frozenset({
    "math", "fractions", "decimal", "itertools", "functools",
    "collections", "sqlite3", "struct", "re", "json",
    "heapq", "bisect", "statistics", "operator",
    "hashlib", "hmac", "zlib", "base64", "random",
})

FORBIDDEN_NAMES = frozenset({
    "open", "exec", "eval", "compile", "__import__", "input", "breakpoint",
    "globals", "locals", "vars", "dir", "getattr", "setattr", "delattr",
    "hasattr", "type", "object", "super", "memoryview", "help", "copyright",
    "credits", "license", "exit", "quit", "os", "sys", "subprocess", "socket",
    "pathlib", "shutil", "ctypes", "importlib", "builtins", "__builtins__",
    "__loader__", "__spec__", "__file__", "__name__", "__doc__", "__package__",
    "__debug__", "attrgetter", "methodcaller", "update_wrapper", "wraps",
    "singledispatch", "singledispatchmethod", "MethodType", "file_digest",
    "SystemRandom", "enable_load_extension", "load_extension", "set_authorizer",
    "setconfig", "backup",
})

FORBIDDEN_ATTRS = frozenset({
    "format", "format_map", "gi_frame", "gi_code", "cr_frame", "ag_frame",
    "f_globals", "f_locals", "f_builtins", "f_back", "tb_frame",
    "os", "sys", "subprocess", "builtins", "importlib", "io",
    "shutil", "pathlib", "ctypes", "socket",
    "attrgetter", "methodcaller", "update_wrapper", "wraps",
    "singledispatch", "singledispatchmethod", "MethodType", "file_digest",
    "SystemRandom", "enable_load_extension", "load_extension", "set_authorizer",
    "setconfig", "backup",
})

STRIPPED_MODULE_ATTRS = frozenset({
    "attrgetter", "methodcaller", "update_wrapper", "wraps",
    "singledispatch", "singledispatchmethod", "MethodType", "file_digest",
    "SystemRandom", "load", "dump", "open",
})

SAFE_DUNDER_METHODS = frozenset({
    "__init__", "__repr__", "__str__", "__eq__", "__ne__",
    "__lt__", "__le__", "__gt__", "__ge__", "__hash__",
    "__len__", "__iter__", "__next__", "__contains__",
    "__getitem__", "__setitem__", "__add__", "__sub__", "__mul__",
    "__truediv__", "__floordiv__", "__mod__",
})

def _audit_ast(code_str):
    if not isinstance(code_str, str) or not code_str.strip():
        return None, "Empty code payload."
    if len(code_str) > 20000:
        return None, "Code exceeds 20,000-character sandbox limit."
    try:
        tree = _ast.parse(code_str, "<verify_python>", "exec")
    except SyntaxError as exc:
        return None, f"SyntaxError: {exc.msg} (line {exc.lineno})"

    for node in _ast.walk(tree):
        if isinstance(node, _ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in SAFE_MODULES or alias.name != root:
                    return None, f"Blocked import '{alias.name}': only {sorted(SAFE_MODULES)} are permitted."
                if alias.asname and (alias.asname.startswith("__") or alias.asname.endswith("__") or alias.asname in FORBIDDEN_NAMES):
                    return None, f"Blocked import alias '{alias.asname}'."
        elif isinstance(node, _ast.ImportFrom):
            if node.level and node.level > 0:
                return None, "Blocked relative import."
            mod = node.module or ""
            root = mod.split(".")[0]
            if root not in SAFE_MODULES or mod != root:
                return None, f"Blocked import from '{mod}': only {sorted(SAFE_MODULES)} are permitted."
            for alias in node.names:
                if alias.name == "*" or alias.name.startswith("_") or alias.name in FORBIDDEN_NAMES or alias.name in STRIPPED_MODULE_ATTRS:
                    return None, f"Blocked imported symbol '{alias.name}'."
                if alias.asname and (alias.asname.startswith("__") or alias.asname.endswith("__") or alias.asname in FORBIDDEN_NAMES):
                    return None, f"Blocked import alias '{alias.asname}'."
        elif isinstance(node, _ast.Attribute):
            if node.attr.startswith("__") or node.attr.endswith("__"):
                return None, f"Blocked dunder attribute access '.{node.attr}'."
            if node.attr in FORBIDDEN_ATTRS:
                return None, f"Blocked unsafe attribute access '.{node.attr}'."
            if node.attr.startswith("_") and not (isinstance(node.value, _ast.Name) and node.value.id == "self"):
                return None, f"Blocked private attribute access '.{node.attr}' on non-self object."
        elif isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
            if (node.name.startswith("__") or node.name.endswith("__")) and node.name not in SAFE_DUNDER_METHODS:
                return None, f"Blocked dunder method definition '{node.name}'."
            if node.name in FORBIDDEN_NAMES:
                return None, f"Blocked function name '{node.name}'."
        elif isinstance(node, _ast.arg):
            if node.arg.startswith("__") or node.arg.endswith("__") or node.arg in FORBIDDEN_NAMES:
                return None, f"Blocked parameter name '{node.arg}'."
        elif isinstance(node, _ast.ClassDef):
            if node.keywords:
                return None, "Blocked class keywords (custom metaclasses are disabled in sandbox)."
            if node.name.startswith("__") or node.name.endswith("__") or node.name in FORBIDDEN_NAMES:
                return None, f"Blocked class name '{node.name}'."
        elif isinstance(node, _ast.Name):
            if node.id.startswith("__") or node.id.endswith("__"):
                return None, f"Blocked dunder identifier '{node.id}'."
            if node.id in FORBIDDEN_NAMES:
                return None, f"Blocked identifier '{node.id}'."
    return tree, None

_orig_import = _real_builtins.__import__
_orig_build_class = _real_builtins.__build_class__

def _safe_build_class(func, name, *bases, **kwds):
    if kwds:
        raise PermissionError("Custom metaclasses are disabled in sandbox.")
    for b in bases:
        mod_name = getattr(b, "__module__", "")
        if mod_name != "<verify_python>" and b not in (Exception, ValueError, TypeError, RuntimeError):
            raise PermissionError(f"Inheriting from '{b}' is disabled in sandbox.")
    return _orig_build_class(func, name, *bases)

_SAFE_SQLITE_READ_PRAGMAS = frozenset({"table_info", "table_xinfo", "index_list", "index_info", "foreign_key_list"})

def _make_safe_sqlite3():
    _real_sq = _orig_import("sqlite3", None, None, (), 0)
    proxy = types.ModuleType("sqlite3")

    def _authorizer(action_code, arg1, arg2, dbname, source):
        # 24 = SQLITE_ATTACH, 25 = SQLITE_DETACH
        if action_code in (24, 25):
            return _real_sq.SQLITE_DENY
        # 19 = SQLITE_PRAGMA: deny all writes and non-introspection pragmas
        if action_code == 19:
            p_name = (arg1 or "").lower()
            if arg2 is not None or p_name not in _SAFE_SQLITE_READ_PRAGMAS:
                return _real_sq.SQLITE_DENY
        return _real_sq.SQLITE_OK

    def _wrap_cursor(real_cur, conn_proxy):
        class _SafeCursor:
            __module__ = "<verify_python>"
            def execute(self, sql, parameters=()):
                real_cur.execute(sql, parameters)
                return self
            def executemany(self, sql, seq_of_parameters):
                real_cur.executemany(sql, seq_of_parameters)
                return self
            def executescript(self, sql_script):
                real_cur.executescript(sql_script)
                return self
            def fetchone(self):
                return real_cur.fetchone()
            def fetchmany(self, size=None):
                return real_cur.fetchmany() if size is None else real_cur.fetchmany(size)
            def fetchall(self):
                return real_cur.fetchall()
            def close(self):
                return real_cur.close()
            @property
            def description(self):
                return real_cur.description
            @property
            def rowcount(self):
                return real_cur.rowcount
            @property
            def lastrowid(self):
                return real_cur.lastrowid
            @property
            def arraysize(self):
                return real_cur.arraysize
            @arraysize.setter
            def arraysize(self, val):
                real_cur.arraysize = val
            @property
            def connection(self):
                return conn_proxy
            def __iter__(self):
                return iter(real_cur)
            def __next__(self):
                return next(real_cur)
        return _SafeCursor()

    def _wrap_connection(real_con):
        class _SafeConnection:
            __module__ = "<verify_python>"
            def execute(self, sql, parameters=()):
                return _wrap_cursor(real_con.execute(sql, parameters), self)
            def executemany(self, sql, seq_of_parameters):
                return _wrap_cursor(real_con.executemany(sql, seq_of_parameters), self)
            def executescript(self, sql_script):
                return _wrap_cursor(real_con.executescript(sql_script), self)
            def cursor(self):
                return _wrap_cursor(real_con.cursor(), self)
            def commit(self):
                return real_con.commit()
            def rollback(self):
                return real_con.rollback()
            def close(self):
                return real_con.close()
            @property
            def row_factory(self):
                return real_con.row_factory
            @row_factory.setter
            def row_factory(self, val):
                real_con.row_factory = val
            def __enter__(self):
                return self
            def __exit__(self, exc_type, exc_val, exc_tb):
                if exc_type is None:
                    real_con.commit()
                else:
                    real_con.rollback()
                return False
        return _SafeConnection()

    def _safe_connect(database=":memory:", *args, **kwargs):
        if database != ":memory:":
            raise PermissionError("sqlite3.connect is restricted to ':memory:' only.")
        if kwargs.get("uri"):
            raise PermissionError("sqlite3 URI connections are disabled in sandbox.")
        real_con = _real_sq.connect(":memory:", *args, **kwargs)
        real_con.set_authorizer(_authorizer)
        return _wrap_connection(real_con)

    proxy.connect = _safe_connect
    for attr in ("Row", "Error", "DatabaseError", "IntegrityError", "OperationalError", "ProgrammingError", "PARSE_DECLTYPES", "PARSE_COLNAMES"):
        if hasattr(_real_sq, attr):
            setattr(proxy, attr, getattr(_real_sq, attr))
    return proxy

_module_proxies = {}

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0:
        raise ImportError("Relative imports are blocked.")
    root = name.split(".")[0]
    if root not in SAFE_MODULES or name != root:
        raise ImportError(f"Module '{name}' is not allowed in sandbox.")
    if root in _module_proxies:
        return _module_proxies[root]
    if root == "sqlite3":
        proxy = _make_safe_sqlite3()
        _module_proxies[root] = proxy
        return proxy
    real_mod = _orig_import(root, None, None, (), 0)
    proxy = types.ModuleType(root)
    for k, v in vars(real_mod).items():
        if not k.startswith("_") and k not in STRIPPED_MODULE_ATTRS and not isinstance(v, types.ModuleType):
            setattr(proxy, k, v)
    _module_proxies[root] = proxy
    return proxy

SAFE_BUILTINS = {
    "__import__": _safe_import,
    "__build_class__": _safe_build_class,
    "abs": abs, "all": all, "any": any, "ascii": ascii, "bin": bin,
    "bool": bool, "bytearray": bytearray, "bytes": bytes, "callable": callable,
    "chr": chr, "complex": complex, "dict": dict, "divmod": divmod,
    "enumerate": enumerate, "filter": filter, "float": float, "format": format,
    "frozenset": frozenset, "hash": hash, "hex": hex, "int": int,
    "isinstance": isinstance, "issubclass": issubclass, "iter": iter,
    "len": len, "list": list, "map": map, "max": max, "min": min,
    "next": next, "oct": oct, "ord": ord, "pow": pow, "print": print,
    "range": range, "repr": repr, "reversed": reversed, "round": round,
    "set": set, "slice": slice, "sorted": sorted, "str": str,
    "sum": sum, "tuple": tuple, "zip": zip,
    "Exception": Exception, "ValueError": ValueError, "TypeError": TypeError,
    "ZeroDivisionError": ZeroDivisionError, "IndexError": IndexError,
    "KeyError": KeyError, "AssertionError": AssertionError, "RuntimeError": RuntimeError,
    "StopIteration": StopIteration, "ArithmeticError": ArithmeticError, "OverflowError": OverflowError,
}

code = sys.stdin.read()
tree, audit_err = _audit_ast(code)
if audit_err is not None:
    sys.stdout.write(json.dumps({
        "ok": False,
        "blocked": True,
        "error_type": "SandboxAuditError",
        "stdout": "",
        "error": audit_err,
        "exec_ms": 0.0,
    }, ensure_ascii=False))
    sys.exit(0)

# Pre-warm safe module imports BEFORE arming the runtime CPython audit hook (so stdlib internal file loads work cleanly).
_BLOCKED_AUDIT_PREFIXES = (
    "os.", "subprocess.", "socket.", "ctypes.", "shutil.", "winreg.", "msvcrt.",
    "webbrowser.", "urllib.", "http.", "ftplib.", "smtplib.", "ssl.", "signal.",
    "pty.", "fcntl.", "mmap.", "tempfile.", "pathlib.", "glob.",
)
_BLOCKED_AUDIT_EVENTS = frozenset({
    "open", "sys.addaudithook", "sys._getframe", "sys._current_frames",
    "sys.settrace", "sys.setprofile", "sys.excepthook", "sys.unraisablehook",
    "sqlite3.enable_load_extension", "sqlite3.load_extension",
    "builtins.input", "gc.get_objects", "gc.get_referrers", "gc.get_referents",
    "pickle.find_class",
})

def _install_audit_hook():
    armed = [False]
    def _hook(event, args):
        if not armed[0]:
            return
        if event in _BLOCKED_AUDIT_EVENTS or event.startswith(_BLOCKED_AUDIT_PREFIXES):
            raise PermissionError(f"Sandbox audit hook blocked runtime event '{event}'.")
        if event == "sqlite3.connect":
            db = args[1] if len(args) >= 2 else (args[0] if len(args) == 1 else None)
            if db != ":memory:":
                raise PermissionError("Sandbox audit hook blocked non-memory sqlite3.connect.")
    sys.addaudithook(_hook)
    return armed

# Pre-populate proxies for any whitelisted modules imported by user code before arming `open` block
for _n in _ast.walk(tree):
    if isinstance(_n, _ast.Import):
        for _a in _n.names:
            _safe_import(_a.name.split(".")[0])
    elif isinstance(_n, _ast.ImportFrom) and _n.module:
        _safe_import(_n.module.split(".")[0])

_audit_armed = _install_audit_hook()

buf_out = io.StringIO()
buf_err = io.StringIO()
old_out, old_err = sys.stdout, sys.stderr
sys.stdout, sys.stderr = buf_out, buf_err

t0 = time.perf_counter()
ok = True
err_type = ""
err_msg = ""
try:
    last_expr_compiled = None
    if tree.body and isinstance(tree.body[-1], _ast.Expr):
        last_node = tree.body.pop()
        last_expr_compiled = compile(_ast.Expression(last_node.value), "<verify_python>", "eval")
    ns = {"__builtins__": SAFE_BUILTINS, "__name__": "<verify_python>"}
    _audit_armed[0] = True
    exec(compile(tree, "<verify_python>", "exec"), ns, ns)
    if last_expr_compiled is not None:
        val = eval(last_expr_compiled, ns, ns)
        if val is not None and not buf_out.getvalue().strip():
            print(repr(val))
except Exception as exc:
    ok = False
    err_type = type(exc).__name__
    err_msg = f"{err_type}: {exc}"
finally:
    _audit_armed[0] = False
    exec_ms = (time.perf_counter() - t0) * 1000.0
    sys.stdout, sys.stderr = old_out, old_err

out_s = buf_out.getvalue()[:4096]
err_s = buf_err.getvalue()[:1024]
if err_s and not err_msg:
    err_msg = err_s
sys.stdout.write(json.dumps({
    "ok": ok,
    "blocked": False,
    "error_type": err_type,
    "stdout": out_s,
    "error": err_msg,
    "exec_ms": round(exec_ms, 3),
}, ensure_ascii=False))
""";

    public string PythonExecutable { get; }
    public int DefaultTimeoutMs { get; }

    public PythonSandboxRunner(string? pythonExecutable = null, int defaultTimeoutMs = 3000)
    {
        PythonExecutable = ResolvePythonExecutable(pythonExecutable);
        DefaultTimeoutMs = Math.Clamp(defaultTimeoutMs, 200, 30_000);
    }

    public static string ResolvePythonExecutable(string? configuredPath)
    {
        if (!string.IsNullOrWhiteSpace(configuredPath))
            return configuredPath.Trim();

        string[] candidates = OperatingSystem.IsWindows()
            ? ["python", "python3"]
            : ["python3", "python"];

        foreach (string candidate in candidates)
        {
            if (CanRunPythonVersion(candidate))
                return candidate;
        }

        return OperatingSystem.IsWindows() ? "python" : "python3";
    }

    private static bool CanRunPythonVersion(string exe)
    {
        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = exe,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            };
            psi.ArgumentList.Add("--version");

            using Process? proc = Process.Start(psi);
            if (proc == null) return false;
            if (!proc.WaitForExit(2000))
            {
                try { proc.Kill(entireProcessTree: true); } catch { }
                return false;
            }
            return proc.ExitCode == 0;
        }
        catch
        {
            return false;
        }
    }

    public Task<SandboxResult> ExecuteAsync(string code, CancellationToken cancellationToken = default) =>
        ExecuteAsync(code, DefaultTimeoutMs, cancellationToken);

    public async Task<SandboxResult> ExecuteAsync(
        string code,
        int timeoutMs,
        CancellationToken cancellationToken = default)
    {
        var sw = Stopwatch.StartNew();

        if (string.IsNullOrWhiteSpace(code))
        {
            return new SandboxResult(
                Ok: false,
                Blocked: true,
                TimedOut: false,
                ErrorType: "SandboxAuditError",
                Stdout: string.Empty,
                Error: "Empty code payload.",
                ExecMs: 0.0,
                WallMs: Math.Round(sw.Elapsed.TotalMilliseconds, 3));
        }

        if (code.Length > MaxCodeChars)
        {
            return new SandboxResult(
                Ok: false,
                Blocked: true,
                TimedOut: false,
                ErrorType: "SandboxAuditError",
                Stdout: string.Empty,
                Error: $"Code exceeds {MaxCodeChars:N0}-character sandbox limit.",
                ExecMs: 0.0,
                WallMs: Math.Round(sw.Elapsed.TotalMilliseconds, 3));
        }

        int effectiveTimeoutMs = Math.Clamp(timeoutMs, 200, 30_000);
        string tempDir = Path.Combine(Path.GetTempPath(), "glacier_sym_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);

        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = PythonExecutable,
                WorkingDirectory = tempDir,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardInput = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                StandardInputEncoding = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false),
                StandardOutputEncoding = Encoding.UTF8,
                StandardErrorEncoding = Encoding.UTF8
            };

            // Strictly ArgumentList only — zero shell interpolation.
            psi.ArgumentList.Add("-I");
            psi.ArgumentList.Add("-S");
            psi.ArgumentList.Add("-c");
            psi.ArgumentList.Add(SandboxRunnerScript);

            // Minimal sanitized environment isolated to tempDir.
            psi.Environment.Clear();
            psi.Environment["PYTHONDONTWRITEBYTECODE"] = "1";
            psi.Environment["PYTHONUTF8"] = "1";
            if (OperatingSystem.IsWindows())
            {
                string? sysRoot = Environment.GetEnvironmentVariable("SystemRoot");
                if (!string.IsNullOrEmpty(sysRoot))
                    psi.Environment["SystemRoot"] = sysRoot;
                psi.Environment["TEMP"] = tempDir;
                psi.Environment["TMP"] = tempDir;
            }
            else
            {
                psi.Environment["PATH"] = "/usr/bin:/bin";
                psi.Environment["HOME"] = tempDir;
                psi.Environment["TMPDIR"] = tempDir;
            }

            using Process? proc = Process.Start(psi);
            if (proc == null)
            {
                return new SandboxResult(
                    Ok: false,
                    Blocked: false,
                    TimedOut: false,
                    ErrorType: "ProcessStartError",
                    Stdout: string.Empty,
                    Error: $"Failed to start Python sandbox executable '{PythonExecutable}'.",
                    ExecMs: 0.0,
                    WallMs: Math.Round(sw.Elapsed.TotalMilliseconds, 3));
            }

            using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            timeoutCts.CancelAfter(effectiveTimeoutMs);

            Task<string> stdoutTask = ReadBoundedAsync(proc.StandardOutput, MaxStreamReadChars, timeoutCts.Token);
            Task<string> stderrTask = ReadBoundedAsync(proc.StandardError, 8192, timeoutCts.Token);

            try
            {
                await proc.StandardInput.WriteAsync(code.AsMemory(), timeoutCts.Token).ConfigureAwait(false);
                await proc.StandardInput.FlushAsync(timeoutCts.Token).ConfigureAwait(false);
                proc.StandardInput.Close();

                await proc.WaitForExitAsync(timeoutCts.Token).ConfigureAwait(false);
                string rawOut = (await stdoutTask.ConfigureAwait(false)).Trim();
                string rawErr = (await stderrTask.ConfigureAwait(false)).Trim();
                sw.Stop();

                return ParseRunnerJson(rawOut, rawErr, proc.ExitCode, sw.Elapsed.TotalMilliseconds);
            }
            catch (OperationCanceledException)
            {
                KillProcessTreeSafe(proc);
                if (cancellationToken.IsCancellationRequested)
                    throw;

                sw.Stop();
                return new SandboxResult(
                    Ok: false,
                    Blocked: false,
                    TimedOut: true,
                    ErrorType: "TimeoutExpired",
                    Stdout: string.Empty,
                    Error: $"TimeoutExpired: execution exceeded {effectiveTimeoutMs}ms limit.",
                    ExecMs: effectiveTimeoutMs,
                    WallMs: Math.Round(sw.Elapsed.TotalMilliseconds, 3));
            }
            finally
            {
                if (!proc.HasExited)
                    KillProcessTreeSafe(proc);
            }
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception ex)
        {
            sw.Stop();
            return new SandboxResult(
                Ok: false,
                Blocked: false,
                TimedOut: false,
                ErrorType: ex.GetType().Name,
                Stdout: string.Empty,
                Error: ex.Message,
                ExecMs: 0.0,
                WallMs: Math.Round(sw.Elapsed.TotalMilliseconds, 3));
        }
        finally
        {
            try
            {
                if (Directory.Exists(tempDir))
                    Directory.Delete(tempDir, recursive: true);
            }
            catch
            {
                // Best-effort isolated directory cleanup
            }
        }
    }

    private static SandboxResult ParseRunnerJson(string rawOut, string rawErr, int exitCode, double wallMs)
    {
        if (!string.IsNullOrEmpty(rawOut))
        {
            try
            {
                using JsonDocument doc = JsonDocument.Parse(rawOut);
                JsonElement root = doc.RootElement;
                if (root.ValueKind == JsonValueKind.Object)
                {
                    bool ok = root.TryGetProperty("ok", out JsonElement okEl) && okEl.ValueKind == JsonValueKind.True;
                    bool blocked = root.TryGetProperty("blocked", out JsonElement blkEl) && blkEl.ValueKind == JsonValueKind.True;
                    string errType = root.TryGetProperty("error_type", out JsonElement etEl) ? (etEl.GetString() ?? string.Empty) : string.Empty;
                    string stdout = root.TryGetProperty("stdout", out JsonElement outEl) ? (outEl.GetString() ?? string.Empty) : string.Empty;
                    string error = root.TryGetProperty("error", out JsonElement errEl) ? (errEl.GetString() ?? string.Empty) : string.Empty;
                    double execMs = root.TryGetProperty("exec_ms", out JsonElement msEl) && msEl.TryGetDouble(out double d) ? d : 0.0;

                    return new SandboxResult(
                        Ok: ok,
                        Blocked: blocked,
                        TimedOut: false,
                        ErrorType: errType,
                        Stdout: stdout,
                        Error: error,
                        ExecMs: Math.Round(execMs, 3),
                        WallMs: Math.Round(wallMs, 3));
                }
            }
            catch (JsonException)
            {
                // Fall through to RuntimeCrash
            }
        }

        string errSummary = !string.IsNullOrEmpty(rawErr)
            ? rawErr[..Math.Min(rawErr.Length, 1024)]
            : $"Sandbox exited with code {exitCode}";

        return new SandboxResult(
            Ok: false,
            Blocked: false,
            TimedOut: false,
            ErrorType: "RuntimeCrash",
            Stdout: rawOut.Length > 2048 ? rawOut[..2048] : rawOut,
            Error: errSummary,
            ExecMs: Math.Round(wallMs, 3),
            WallMs: Math.Round(wallMs, 3));
    }

    private static async Task<string> ReadBoundedAsync(StreamReader reader, int maxChars, CancellationToken ct)
    {
        var sb = new StringBuilder();
        char[] buf = new char[2048];
        try
        {
            while (true)
            {
                int n = await reader.ReadAsync(buf.AsMemory(0, buf.Length), ct).ConfigureAwait(false);
                if (n <= 0) break;
                int remaining = maxChars - sb.Length;
                if (remaining > 0)
                    sb.Append(buf, 0, Math.Min(n, remaining));
            }
        }
        catch (OperationCanceledException)
        {
            // Expected on timeout/cancellation
        }
        return sb.ToString();
    }

    private static void KillProcessTreeSafe(Process proc)
    {
        try
        {
            if (!proc.HasExited)
                proc.Kill(entireProcessTree: true);
        }
        catch
        {
        }
        try
        {
            proc.WaitForExit(1000);
        }
        catch
        {
        }
    }
}
