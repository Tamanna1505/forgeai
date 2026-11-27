"""Minimal stand-in for the `streamlit` module, enough to execute app.py top to bottom in tests.

Widgets return their default values unless overridden in `PRESS` (buttons / form submits / chat input
keyed by label prefix). st.rerun() and st.stop() raise, like the real thing.
"""
import types


class Rerun(Exception):
    pass


class Stop(Exception):
    pass


class _State(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)

    def __setattr__(self, k, v):
        self[k] = v


PRESS: dict = {}
CALLS: list = []
session_state = _State()
secrets: dict = {}


def _pressed(label):
    for k, v in PRESS.items():
        if str(label).startswith(k):
            return v
    return None


class _Ctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __getattr__(self, name):  # columns/tabs/sidebar expose the same API
        return globals()[name]


def _rec(name):
    def f(*a, **k):
        CALLS.append((name, a[:1]))
        return None
    return f


for _n in ["set_page_config", "title", "caption", "header", "subheader", "write", "markdown", "info", "success",
           "warning", "error", "code", "json", "metric", "dataframe", "download_button"]:
    globals()[_n] = _rec(_n)


def cache_data(*a, **k):
    return lambda f: f


def selectbox(label, options, index=0, **k):
    CALLS.append(("selectbox", (label,)))
    v = _pressed(label)
    return v if v is not None else list(options)[index]


def radio(label, options, index=0, **k):
    v = _pressed(label)
    return v if v is not None else list(options)[index]


def text_input(label, value="", **k):
    v = _pressed(label)
    return v if v is not None else value


def text_area(label, value="", **k):
    v = _pressed(label)
    return v if v is not None else value


def number_input(label, min_value=None, max_value=None, value=None, **k):
    return value


def checkbox(label, value=False, **k):
    return value


def file_uploader(*a, **k):
    return _pressed(a[0]) if a else None


def button(label, **k):
    CALLS.append(("button", (label,)))
    return bool(_pressed(label))


def form_submit_button(label, **k):
    CALLS.append(("form_submit_button", (label,)))
    return bool(_pressed(label))


def chat_input(label, **k):
    return _pressed(label)


def columns(n, **k):
    return [_Ctx() for _ in range(n if isinstance(n, int) else len(n))]


def tabs(labels):
    return [_Ctx() for _ in labels]


def form(*a, **k):
    return _Ctx()


def expander(*a, **k):
    return _Ctx()


def status(*a, **k):
    return _Ctx()


def spinner(*a, **k):
    return _Ctx()


def chat_message(*a, **k):
    return _Ctx()


sidebar = _Ctx()


def rerun():
    raise Rerun()


def stop():
    raise Stop()


def as_module():
    m = types.ModuleType("streamlit")
    m.__dict__.update({k: v for k, v in globals().items() if not k.startswith("__")})
    return m
