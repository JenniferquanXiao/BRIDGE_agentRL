import os


def patch_ray_for_hidepid() -> None:
    """Patch Ray startup for procfs mounted with hidepid=noaccess.

    TSUBAME compute nodes mount procfs with hidepid=noaccess. Ray 2.55 may start
    dashboard/API-server processes even when include_dashboard=False, then use
    psutil to inspect process ancestry/children. That can fail before the raylet
    starts because ordinary jobs cannot read unrelated /proc/<pid>/stat files.
    """
    if os.environ.get("VERLTOOL_RAY_HIDEPID_COMPAT") != "1":
        return

    try:
        import psutil
        import ray._private.node as ray_node
    except Exception as exc:
        print(f"VERLTOOL_RAY_HIDEPID_COMPAT could not import Ray patch targets: {exc}", flush=True)
        return

    if getattr(ray_node.Node, "_verltool_hidepid_compat_patched", False):
        return

    original_system_processes = ray_node.Node._get_system_processes_for_resource_isolation

    def system_processes_without_access_denied(self):
        try:
            return original_system_processes(self)
        except psutil.AccessDenied as exc:
            system_process_pids = [str(p[0].process.pid) for p in self.all_processes.values()]
            print(
                "VERLTOOL_RAY_HIDEPID_COMPAT ignored psutil.AccessDenied "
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
