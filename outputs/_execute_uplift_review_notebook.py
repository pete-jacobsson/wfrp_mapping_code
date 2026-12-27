"""Execute the uplift review notebook and persist outputs."""

from __future__ import annotations

import json
from pathlib import Path

from jupyter_client import KernelManager

NOTEBOOK_PATH = Path("/workspaces/wfrp_mapping_code/20261227_uplift_review_notebook.ipynb")


def main() -> None:
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    km = KernelManager(kernel_name="wfrp-mapping-code")
    km.start_kernel()
    client = km.client()
    client.start_channels()
    client.wait_for_ready(timeout=60)

    try:
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            print(f"=== executing cell {index} ===", flush=True)
            msg_id = client.execute(source, store_history=True)
            outputs: list[dict[str, object]] = []
            execution_count = None
            while True:
                msg = client.get_iopub_msg(timeout=600)
                if msg["parent_header"].get("msg_id") != msg_id:
                    continue
                msg_type = msg["msg_type"]
                content = msg["content"]
                if msg_type == "status" and content.get("execution_state") == "idle":
                    break
                if msg_type == "execute_input":
                    execution_count = content.get("execution_count")
                elif msg_type == "stream":
                    outputs.append(
                        {
                            "output_type": "stream",
                            "name": content["name"],
                            "text": content["text"]
                            if isinstance(content["text"], list)
                            else [content["text"]],
                        }
                    )
                    print(content["text"], end="", flush=True)
                elif msg_type == "error":
                    outputs.append(
                        {
                            "output_type": "error",
                            "ename": content["ename"],
                            "evalue": content["evalue"],
                            "traceback": content["traceback"],
                        }
                    )
                    print("\n".join(content["traceback"]), flush=True)
                    cell["outputs"] = outputs
                    cell["execution_count"] = execution_count
                    NOTEBOOK_PATH.write_text(
                        json.dumps(notebook, indent=1), encoding="utf-8"
                    )
                    raise RuntimeError(f"cell {index} failed: {content['ename']}: {content['evalue']}")
                elif msg_type in {"display_data", "execute_result"}:
                    output: dict[str, object] = {
                        "output_type": msg_type,
                        "data": content.get("data", {}),
                        "metadata": content.get("metadata", {}),
                    }
                    if msg_type == "execute_result":
                        output["execution_count"] = content.get("execution_count")
                    outputs.append(output)
            cell["outputs"] = outputs
            cell["execution_count"] = execution_count
            NOTEBOOK_PATH.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
            print(f"=== cell {index} ok ===", flush=True)
    finally:
        client.stop_channels()
        km.shutdown_kernel(now=True)


if __name__ == "__main__":
    main()
