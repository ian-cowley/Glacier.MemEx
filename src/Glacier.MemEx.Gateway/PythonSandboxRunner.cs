using System.Diagnostics;
using System.Runtime.InteropServices;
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
/// with pre-exec scope-aware static AST auditing, public-only non-module `types.ModuleType` proxies,
/// `_safe_build_class` metaclass/inheritance/receiver guards, `sqlite3 ':memory:'` enforcement,
/// bounded output streams, POSIX `RLIMIT_CPU`/`RLIMIT_AS`, Windows Job Object 512 MiB memory +
/// kill-on-close limits, REPL last-expression auto-echo, empty temp dir cleanup,
/// and guaranteed process-tree termination on timeout.
/// </summary>
public sealed class PythonSandboxRunner
{
    public const int MaxCodeChars = 20_000;
    public const long MaxMemoryBytes = 512L * 1024L * 1024L;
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

class _AstAuditor(_ast.NodeVisitor):
    def __init__(self):
        self.error = None
        self._in_class_body = False
        self._allow_self_private = False

    def _fail(self, msg):
        if self.error is None:
            self.error = msg

    def _check_ident(self, name, kind):
        if name.startswith("__") or name.endswith("__") or name in FORBIDDEN_NAMES:
            self._fail(f"Blocked {kind} '{name}'.")

    def visit_Import(self, node):
        for alias in node.names:
            root = alias.name.split(".")[0]
            if root not in SAFE_MODULES or alias.name != root:
                self._fail(f"Blocked import '{alias.name}': only {sorted(SAFE_MODULES)} are permitted.")
                return
            if alias.asname:
                self._check_ident(alias.asname, "import alias")
                if alias.asname == "self":
                    self._fail("Blocked rebinding of reserved name 'self'.")

    def visit_ImportFrom(self, node):
        if node.level and node.level > 0:
            self._fail("Blocked relative import.")
            return
        mod = node.module or ""
        root = mod.split(".")[0]
        if root not in SAFE_MODULES or mod != root:
            self._fail(f"Blocked import from '{mod}': only {sorted(SAFE_MODULES)} are permitted.")
            return
        for alias in node.names:
            if alias.name == "*" or alias.name.startswith("_") or alias.name in FORBIDDEN_NAMES or alias.name in STRIPPED_MODULE_ATTRS:
                self._fail(f"Blocked imported symbol '{alias.name}'.")
                return
            if alias.asname:
                self._check_ident(alias.asname, "import alias")
                if alias.asname == "self":
                    self._fail("Blocked rebinding of reserved name 'self'.")

    def visit_Attribute(self, node):
        if node.attr.startswith("__") or node.attr.endswith("__"):
            self._fail(f"Blocked dunder attribute access '.{node.attr}'.")
            return
        if node.attr in FORBIDDEN_ATTRS:
            self._fail(f"Blocked unsafe attribute access '.{node.attr}'.")
            return
        if node.attr.startswith("_"):
            is_scoped_self = (
                self._allow_self_private
                and isinstance(node.value, _ast.Name)
                and node.value.id == "self"
            )
            if not is_scoped_self:
                self._fail(f"Blocked private attribute access '.{node.attr}'.")
                return
        self.generic_visit(node)

    def visit_ClassDef(self, node):
        if node.keywords:
            self._fail("Blocked class keywords (custom metaclasses are disabled in sandbox).")
            return
        self._check_ident(node.name, "class name")
        if node.name == "self":
            self._fail("Blocked rebinding of reserved name 'self'.")
            return
        for b in node.bases:
            self.visit(b)
        for d in node.decorator_list:
            self.visit(d)
        prev_in_class = self._in_class_body
        prev_allow_self = self._allow_self_private
        self._in_class_body = True
        self._allow_self_private = False
        for stmt in node.body:
            self.visit(stmt)
        self._in_class_body = prev_in_class
        self._allow_self_private = prev_allow_self

    def _visit_func(self, node):
        if (node.name.startswith("__") or node.name.endswith("__")) and node.name not in SAFE_DUNDER_METHODS:
            self._fail(f"Blocked dunder method definition '{node.name}'.")
            return
        if node.name in FORBIDDEN_NAMES:
            self._fail(f"Blocked function name '{node.name}'.")
            return
        if node.name == "self":
            self._fail("Blocked rebinding of reserved name 'self'.")
            return
        is_staticmethod = any(isinstance(d, _ast.Name) and d.id == "staticmethod" for d in node.decorator_list)
        all_pos = list(node.args.posonlyargs) + list(node.args.args)
        first_is_self = bool(all_pos) and all_pos[0].arg == "self"
        for a in all_pos + list(node.args.kwonlyargs):
            self.visit(a)
        if node.args.vararg:
            self.visit(node.args.vararg)
        if node.args.kwarg:
            self.visit(node.args.kwarg)
        for d in node.decorator_list:
            self.visit(d)
        for d in node.args.defaults:
            self.visit(d)
        for d in node.args.kw_defaults:
            if d is not None:
                self.visit(d)
        if node.returns is not None:
            self.visit(node.returns)
        prev_in_class = self._in_class_body
        prev_allow_self = self._allow_self_private
        self._in_class_body = False
        self._allow_self_private = bool(prev_in_class and not is_staticmethod and first_is_self)
        for stmt in node.body:
            self.visit(stmt)
        self._in_class_body = prev_in_class
        self._allow_self_private = prev_allow_self

    def visit_FunctionDef(self, node):
        self._visit_func(node)

    def visit_AsyncFunctionDef(self, node):
        self._visit_func(node)

    def visit_Lambda(self, node):
        prev_in_class = self._in_class_body
        prev_allow_self = self._allow_self_private
        self._in_class_body = False
        self._allow_self_private = False
        self.generic_visit(node)
        self._in_class_body = prev_in_class
        self._allow_self_private = prev_allow_self

    def visit_arg(self, node):
        self._check_ident(node.arg, "parameter name")
        if node.annotation is not None:
            self.visit(node.annotation)

    def visit_ExceptHandler(self, node):
        if node.name == "self":
            self._fail("Blocked rebinding of reserved name 'self'.")
            return
        if node.name:
            self._check_ident(node.name, "exception handler name")
        self.generic_visit(node)

    def visit_Name(self, node):
        self._check_ident(node.id, "identifier")
        if node.id == "self" and isinstance(node.ctx, (_ast.Store, _ast.Del)):
            self._fail("Blocked rebinding of reserved name 'self'.")

def _audit_ast(code_str):
    if not isinstance(code_str, str) or not code_str.strip():
        return None, "Empty code payload."
    if len(code_str) > 20000:
        return None, "Code exceeds 20,000-character sandbox limit."
    try:
        tree = _ast.parse(code_str, "<verify_python>", "exec")
    except SyntaxError as exc:
        return None, f"SyntaxError: {exc.msg} (line {exc.lineno})"

    auditor = _AstAuditor()
    auditor.visit(tree)
    if auditor.error is not None:
        return None, auditor.error
    return tree, None

_orig_import = _real_builtins.__import__
_orig_build_class = _real_builtins.__build_class__

def _guard_user_method(fn):
    def _wrapped(*args, **kwargs):
        if not args or getattr(type(args[0]), "__module__", "") != "<verify_python>":
            raise PermissionError("Sandbox method receiver must be a user-defined sandbox object.")
        return fn(*args, **kwargs)
    return _wrapped

def _safe_build_class(func, name, *bases, **kwds):
    if kwds:
        raise PermissionError("Custom metaclasses are disabled in sandbox.")
    for b in bases:
        mod_name = getattr(b, "__module__", "")
        if mod_name != "<verify_python>" and b not in (Exception, ValueError, TypeError, RuntimeError):
            raise PermissionError(f"Inheriting from '{b}' is disabled in sandbox.")
    cls = _orig_build_class(func, name, *bases)
    for attr_name, attr_val in list(cls.__dict__.items()):
        if isinstance(attr_val, types.FunctionType):
            setattr(cls, attr_name, _guard_user_method(attr_val))
        elif isinstance(attr_val, property):
            fget = _guard_user_method(attr_val.fget) if isinstance(attr_val.fget, types.FunctionType) else attr_val.fget
            fset = _guard_user_method(attr_val.fset) if isinstance(attr_val.fset, types.FunctionType) else attr_val.fset
            fdel = _guard_user_method(attr_val.fdel) if isinstance(attr_val.fdel, types.FunctionType) else attr_val.fdel
            setattr(cls, attr_name, property(fget, fset, fdel, attr_val.__doc__))
    return cls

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

class _BoundedStringIO(io.StringIO):
    def __init__(self, cap=16384, hard_limit=262144):
        super().__init__()
        self._cap = cap
        self._hard_limit = hard_limit
        self._total = 0

    def write(self, s):
        if not isinstance(s, str):
            raise TypeError(f"write() argument must be str, not {type(s).__name__}")
        n = len(s)
        self._total += n
        if self._total > self._hard_limit:
            raise MemoryError(f"Sandbox output exceeded {self._hard_limit:,}-character limit.")
        cur_len = super().tell()
        if cur_len < self._cap:
            super().write(s[:self._cap - cur_len])
        return n

    def writelines(self, lines):
        for line in lines:
            self.write(line)

buf_out = _BoundedStringIO(cap=16384, hard_limit=262144)
buf_err = _BoundedStringIO(cap=4096, hard_limit=65536)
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

            using WindowsJobObject? jobObject = OperatingSystem.IsWindows()
                ? WindowsJobObject.TryCreateAndAssign(proc, MaxMemoryBytes)
                : null;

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

    private sealed class WindowsJobObject : IDisposable
    {
        private const int JobObjectExtendedLimitInformationClass = 9;
        private const uint JobObjectLimitProcessMemory = 0x00000100;
        private const uint JobObjectLimitJobMemory = 0x00000200;
        private const uint JobObjectLimitKillOnJobClose = 0x00002000;

        private IntPtr _handle;

        private WindowsJobObject(IntPtr handle) => _handle = handle;

        public static WindowsJobObject? TryCreateAndAssign(Process process, long maxMemoryBytes)
        {
            IntPtr job = CreateJobObjectW(IntPtr.Zero, null);
            if (job == IntPtr.Zero)
                return null;

            try
            {
                var info = new JobObjectExtendedLimitInformation
                {
                    BasicLimitInformation = new JobObjectBasicLimitInformation
                    {
                        LimitFlags = JobObjectLimitProcessMemory | JobObjectLimitJobMemory | JobObjectLimitKillOnJobClose
                    },
                    ProcessMemoryLimit = (UIntPtr)(ulong)maxMemoryBytes,
                    JobMemoryLimit = (UIntPtr)(ulong)maxMemoryBytes
                };

                int length = Marshal.SizeOf<JobObjectExtendedLimitInformation>();
                if (!SetInformationJobObject(job, JobObjectExtendedLimitInformationClass, ref info, (uint)length))
                {
                    CloseHandle(job);
                    return null;
                }

                if (!AssignProcessToJobObject(job, process.Handle))
                {
                    CloseHandle(job);
                    return null;
                }

                return new WindowsJobObject(job);
            }
            catch
            {
                CloseHandle(job);
                return null;
            }
        }

        public void Dispose()
        {
            if (_handle != IntPtr.Zero)
            {
                CloseHandle(_handle);
                _handle = IntPtr.Zero;
            }
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct JobObjectBasicLimitInformation
        {
            public long PerProcessUserTimeLimit;
            public long PerJobUserTimeLimit;
            public uint LimitFlags;
            public UIntPtr MinimumWorkingSetSize;
            public UIntPtr MaximumWorkingSetSize;
            public uint ActiveProcessLimit;
            public UIntPtr Affinity;
            public uint PriorityClass;
            public uint SchedulingClass;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct IoCounters
        {
            public ulong ReadOperationCount;
            public ulong WriteOperationCount;
            public ulong OtherOperationCount;
            public ulong ReadTransferCount;
            public ulong WriteTransferCount;
            public ulong OtherTransferCount;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct JobObjectExtendedLimitInformation
        {
            public JobObjectBasicLimitInformation BasicLimitInformation;
            public IoCounters IoCounters;
            public UIntPtr ProcessMemoryLimit;
            public UIntPtr JobMemoryLimit;
            public UIntPtr PeakProcessMemoryUsed;
            public UIntPtr PeakJobMemoryUsed;
        }

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern IntPtr CreateJobObjectW(IntPtr lpJobAttributes, string? lpName);

        [DllImport("kernel32.dll", SetLastError = true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        private static extern bool SetInformationJobObject(
            IntPtr hJob,
            int jobObjectInfoClass,
            ref JobObjectExtendedLimitInformation lpJobObjectInfo,
            uint cbJobObjectInfoLength);

        [DllImport("kernel32.dll", SetLastError = true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        private static extern bool AssignProcessToJobObject(IntPtr hJob, IntPtr hProcess);

        [DllImport("kernel32.dll", SetLastError = true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        private static extern bool CloseHandle(IntPtr hObject);
    }
}
