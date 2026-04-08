from __future__ import annotations

import uvicorn


def run() -> None:
    uvicorn.run("vna_agent.api:app", host="0.0.0.0", port=8000, reload=False)
