"""REST + WebSocket API server (optional extra: agentum[server])."""

__all__ = ["create_app"]


def __getattr__(name):
    if name == "create_app":
        from .api import create_app
        return create_app
    raise AttributeError(name)
