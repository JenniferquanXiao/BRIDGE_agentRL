"""Ray CLI compatibility for procfs hidepid clusters.

Python imports sitecustomize automatically when this directory is on
PYTHONPATH. TSUBAME compute nodes deny reading unrelated /proc/<pid>/stat
entries, while Ray 2.55 may inspect dashboard child processes during
``ray start``. Keep this patch scoped to jobs that explicitly opt in with
VERLTOOL_RAY_HIDEPID_COMPAT=1.
"""

from __future__ import annotations

import os


def _is_access_denied(exc: BaseException) -> bool:
    return exc.__class__.__name__ == "AccessDenied"


def _patch_ray_startup() -> None:
    if os.environ.get("VERLTOOL_RAY_HIDEPID_COMPAT") != "1":
        return

    try:
        import ray._private.node as ray_node
    except Exception as exc:  # pragma: no cover - startup diagnostics only
        print(f"VERLTOOL_RAY_HIDEPID_COMPAT could not import Ray node patch target: {exc}", flush=True)
        return

    if getattr(ray_node.Node, "_verltool_hidepid_compat_patched", False):
        return

    original_system_processes = ray_node.Node._get_system_processes_for_resource_isolation

    def system_processes_without_access_denied(self):
        try:
            return original_system_processes(self)
        except Exception as exc:
            if not _is_access_denied(exc):
                raise
            system_process_pids = [str(p[0].process.pid) for p in self.all_processes.values()]
            print(
                "VERLTOOL_RAY_HIDEPID_COMPAT ignored AccessDenied "
                f"during Ray system process scan: {exc}",
                flush=True,
            )
            return ",".join(system_process_pids)

    def skip_api_server(self, *, include_dashboard, raise_on_failure):
        self._webui_url = ""
        print("VERLTOOL_RAY_HIDEPID_COMPAT skipped Ray dashboard/API server startup", flush=True)

    ray_node.Node._get_system_processes_for_resource_isolation = system_processes_without_access_denied
    ray_node.Node.start_api_server = skip_api_server
    ray_node.Node._verltool_hidepid_compat_patched = True


_patch_ray_startup()
