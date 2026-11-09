"""``moeving-calibrate``: measure a platform once, get evaluator-ready profiles.

Sub-commands (each prints ``--help``):

* ``nvlink-box``         one-command calibration of a whole NVLink / NVSwitch
                         machine (compute + fabric) -> ``<out>/<name>.json``
* ``compute``            one-command compute calibration of the local GPU
                         (settle probe, five benches, gates, fit, export, dense
                         validation) -> ``<out>/<card>.json``
* ``validate``           re-run the dense out-of-sample gate on a card profile
* ``rebuild``            re-derive the packaged card profiles from ``calib/data``
* ``fabric nvlink-capture``  torchrun A2A microcalibration (NVLink boxes)
* ``fabric nvlink``      fit the endpoint model -> platform JSON
* ``fabric numa``        host-domain grouping of the local GPUs (PCIe boxes)
* ``fabric pcie-capture`` torchrun phase capture under Nsight (PCIe boxes)
* ``fabric pcie-extract`` Nsight SQLite + capture JSON -> phase cases
* ``fabric pcie``        fit the host-staging rate -> platform JSON
* ``topology graph``     write a resource-graph JSON of a family
* ``topology export``    export a packaged platform's graph as JSON
* ``topology fit``       fit unknown capacity classes from phase cases
* ``topology validate``  error summary of a graph on phase cases
* ``topology platform``  bind a graph + card profile as a platform JSON
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from moeving.calib.platform_json import write_platform_spec


# ------------------------------------------------------------------ compute
def _campaign_config(args: argparse.Namespace, out: Path):
    from moeving.calib.compute.campaign import CampaignConfig
    from moeving.calib.compute.gates import GateThresholds
    from moeving.calib.compute.shapes import DEFAULT_SHAPES, parse_shape
    from moeving.calib.compute.validate_dense import DenseGate

    shapes = list(DEFAULT_SHAPES) + [parse_shape(spec) for spec in args.shape_spec]
    thresholds = GateThresholds(dense=DenseGate(median_pct=args.dense_median_pct, p90_pct=args.dense_p90_pct))
    return CampaignConfig(
        out=out,
        card=args.card,
        tag=args.tag,
        shapes=tuple(shapes),
        main_shapes=tuple(args.main_shapes.split(",")) if args.main_shapes else CampaignConfig.main_shapes,
        tk6_shapes=tuple(s for s in args.tk6_shapes.split(",") if s) if args.tk6_shapes is not None else CampaignConfig.tk6_shapes,
        dense_shape=args.dense_shape,
        dense_ks=tuple(int(k) for k in args.dense_ks.split(",")),
        experiments=tuple(args.experiments.split(",")),
        max_a=args.max_a,
        soak_seconds=args.soak_seconds,
        settle_seconds=args.settle_seconds,
        heat_every=args.heat_every,
        heat_iters=args.heat_iters,
        host_lead=args.host_lead,
        device=args.device,
        python=args.python,
        allow_shared_gpu=args.allow_shared_gpu,
        watch_interval=args.watch_interval,
        thresholds=thresholds,
        venue=args.venue,
    )


def _cmd_compute(args: argparse.Namespace) -> int:
    from moeving.calib.compute.campaign import Campaign, CampaignError

    config = _campaign_config(args, Path(args.out))
    try:
        campaign = Campaign(config)
        profile = campaign.run()
    except CampaignError as exc:
        print(f"calibration stopped: {exc}", file=sys.stderr)
        print(f"report: {config.out / 'report.md'}", file=sys.stderr)
        return 2
    print(f"card profile: {profile}")
    print(f"report: {config.out / 'report.md'}")
    return 0


def _int_list(text: str) -> tuple[int, ...]:
    return tuple(int(item) for item in text.split(",") if item.strip())


def _cmd_nvlink_box(args: argparse.Namespace) -> int:
    from moeving.calib.box import STAGES, BoxCalibration, BoxConfig, BoxError

    out = Path(args.out)
    try:
        config = BoxConfig(
            out=out,
            card=args.card,
            compute=_campaign_config(args, out / "compute"),
            name=args.name,
            world=args.world,
            fabric_runs=args.fabric_runs,
            fabric_rows=_int_list(args.fabric_rows),
            holdout_rows=_int_list(args.holdout_rows),
            core_profile=args.core_profile,
            smoke=not args.no_smoke,
            allow_shared_gpu=args.allow_shared_gpu,
            description=args.description,
            stages=tuple(s for s in args.only.split(",") if s) if args.only else STAGES,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    box = BoxCalibration(config)
    try:
        platform = box.run()
    except BoxError as exc:
        print(f"calibration stopped: {exc}", file=sys.stderr)
        print(f"report: {out / 'BOX_REPORT.md'} (run the same command again to resume)", file=sys.stderr)
        return 2
    print(f"report: {out / 'BOX_REPORT.md'}")
    if platform is not None:
        print(f"platform: {platform}")
    if box.state.get("status") != "done":
        pending = [s for s in STAGES if box.state["stages"][s].get("status") not in ("done", "skipped")]
        print(f"stages still pending: {', '.join(pending)}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    from moeving.calib.compute.validate_dense import DenseGate, validate_card

    verdict = validate_card(
        card=args.card,
        profile=Path(args.profile),
        results=Path(args.results),
        data_tag=args.tag or args.card,
        dense_tag=args.dense_tag,
        shape=args.shape,
        ks=tuple(int(k) for k in args.ks.split(",")),
        gate=DenseGate(median_pct=args.dense_median_pct, p90_pct=args.dense_p90_pct),
    )
    print(json.dumps(verdict, indent=1))
    return 0 if verdict["passed"] else 2


def _cmd_rebuild(args: argparse.Namespace) -> int:
    from moeving.calib.rebuild import rebuild_card_profiles

    profiles = rebuild_card_profiles(args.data, args.out, cards=args.cards)
    for card in profiles:
        print(f"{card}: {Path(args.out) / f'{card}.json' if args.out else 'packaged'}")
    return 0


# ------------------------------------------------------------------- fabric
def _delegate(module: str, argv: Sequence[str]) -> int:
    import importlib

    return int(importlib.import_module(module).main(list(argv)) or 0)


def _cmd_fabric(args: argparse.Namespace) -> int:
    modules = {
        "nvlink-capture": "moeving.calib.fabric.nvlink_capture",
        "nvlink": "moeving.calib.fabric.nvlink",
        "numa": "moeving.calib.fabric.numa",
        "pcie-capture": "moeving.calib.fabric.pcie_capture",
        "pcie": "moeving.calib.fabric.pcie_fit",
    }
    if args.fabric_command == "pcie-extract":
        from moeving.calib.fabric.nsys_extract import cases_from_capture, write_cases

        document = cases_from_capture(args.sqlite, args.capture)
        write_cases(args.output, document)
        print(args.output)
        return 0
    return _delegate(modules[args.fabric_command], args.rest)


# ----------------------------------------------------------------- topology
def _write_json(path: Path, payload: object) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return path


def _cmd_topology_graph(args: argparse.Namespace) -> int:
    from moeving.calib.topology.graphs import endpoint_graph, host_staging_graph, mesh2d_graph

    nodes = [int(v) for v in args.node_by_rank.split(",")] if args.node_by_rank else None
    if args.family == "host_staging":
        spec = host_staging_graph(args.world, node_by_rank=nodes, endpoint_bytes_per_ns=args.endpoint_bytes_per_ns, host_bytes_per_ns=args.host_bytes_per_ns, name=args.name or "host_staging")
    elif args.family == "endpoint":
        spec = endpoint_graph(args.world, tx_bytes_per_ns=args.tx_bytes_per_ns, rx_bytes_per_ns=args.rx_bytes_per_ns, fabric_bytes_per_ns=args.fabric_bytes_per_ns, with_fabric=args.with_fabric, startup_ns=args.startup_ns, name=args.name or "endpoint")
    else:
        spec = mesh2d_graph(args.rows, args.cols, link_bytes_per_ns=args.link_bytes_per_ns, hop_ns=args.hop_ns, startup_ns=args.startup_ns, route=args.route, endpoint_map=args.endpoint_map, port_aware=not args.links_only, name=args.name)
    print(_write_json(args.output, spec))
    return 0


def _cmd_topology_export(args: argparse.Namespace) -> int:
    from moeving.evaluator import Platform, graph_spec_from_model

    platform = Platform.load(args.platform)
    profile = platform.scorer(args.model)
    model = profile.estimator.reference_models["exact"]
    nodes = platform.spec.get("node_by_rank")
    spec = graph_spec_from_model(model, name=f"{platform.name}_export", node_by_rank=nodes, description=platform.spec.get("description"))
    print(_write_json(args.output, spec))
    return 0


def _cmd_topology_fit(args: argparse.Namespace) -> int:
    from moeving.calib.fabric.pcie_fit import load_cases
    from moeving.calib.topology.fit import fit_graph_capacities
    from moeving.evaluator.platform_graph import load_graph_spec

    result = fit_graph_capacities(load_graph_spec(args.graph), load_cases(args.cases), classes=args.classes, fixed_iterations=args.fixed_iterations)
    _write_json(args.output, result.spec)
    if args.report:
        _write_json(args.report, {k: v for k, v in result.to_dict().items() if k != "spec"})
    for c in result.classes:
        flag = "" if c.constrained else f"   ({c.bound.upper()} bound only: the calibration cases do not pin this class from both sides)"
        print(f"{c.name}: {c.capacity_bytes_per_ns:.6f} B/ns over {c.resources} resources{flag}")
    for row in result.summary:
        if row["phase"] == "all" and row["case_count"]:
            print(f"{row['split']}: n={row['case_count']} median RE {row['median_re']:.4f} p90 {row['p90_re']:.4f} max {row['max_re']:.4f}")
    print(args.output)
    return 0 if all(c.constrained for c in result.classes) else 3


def _cmd_topology_validate(args: argparse.Namespace) -> int:
    from moeving.calib.fabric.pcie_fit import load_cases
    from moeving.calib.topology.fit import evaluate_graph
    from moeving.evaluator.platform_graph import load_graph_spec

    result = evaluate_graph(load_graph_spec(args.graph), load_cases(args.cases), fixed_iterations=args.fixed_iterations)
    for row in result["summary"]:
        if row["case_count"]:
            print(f"{row['split']}/{row['phase']}: n={row['case_count']} median RE {row['median_re']:.4f} p90 {row['p90_re']:.4f} max {row['max_re']:.4f}")
    if args.report:
        _write_json(args.report, result)
    return 0


def _cmd_topology_platform(args: argparse.Namespace) -> int:
    from moeving.calib.provenance import sha256_file
    from moeving.evaluator.platform_graph import graph_fingerprint, load_graph_spec

    graph = load_graph_spec(args.graph)
    spec = {
        "name": args.name,
        "description": args.description or graph.get("description"),
        "kind": "resource_graph_wpf",
        "world_size": int(graph["world"]),
        "card": args.card,
        "card_profile": args.card_profile,
        "graph": args.graph if not args.inline else graph,
        "solver": args.solver,
        "report_solver": args.solver,
        "fixed_iterations": args.fixed_iterations,
    }
    target = write_platform_spec(
        args.output,
        spec,
        generator="moeving-calibrate topology platform",
        provenance={"graph_sha256": sha256_file(args.graph), "graph_fingerprint": graph_fingerprint(graph)},
    )
    print(target)
    return 0


# ------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="moeving-calibrate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def compute_options(c: argparse.ArgumentParser) -> None:
        c.add_argument("--tag", help="data tag of the result files (default: card id)")
        c.add_argument("--python", default=sys.executable, help="interpreter with vLLM 0.18 + torch (runs the GPU programs)")
        c.add_argument("--device", type=int, default=0, help="card the compute campaign measures (index among the visible cards)")
        c.add_argument("--experiments", default="main,ratio,k64,tk6,tk6ratio,tk6k64,dense,recheck")
        c.add_argument("--shape-spec", action="append", default=[], help="extra shape name:hidden:inter:experts:topk")
        c.add_argument("--main-shapes", help="comma list of shapes for main/k64 (default: the five top-k-8 shapes)")
        c.add_argument("--tk6-shapes", help="comma list of shapes for tk6/tk6k64 (default: the two top-k-6 shapes; empty to skip)")
        c.add_argument("--dense-shape", default="qwen235b")
        c.add_argument("--dense-ks", default="8,32")
        c.add_argument("--max-a", type=int, default=131072)
        c.add_argument("--soak-seconds", type=float, help="skip the settle probe and soak this long")
        c.add_argument("--settle-seconds", type=float, default=300.0)
        c.add_argument("--heat-every", type=int, default=4)
        c.add_argument("--heat-iters", type=int, default=4)
        c.add_argument("--host-lead", default="off", help="off | auto | microseconds: keep the card from waiting for the host inside a timed window (a fast card under a slow or busy host; the bench stops with HOSTBOUND when it is needed)")
        c.add_argument("--dense-median-pct", type=float, default=5.0)
        c.add_argument("--dense-p90-pct", type=float, default=12.0)
        c.add_argument("--allow-shared-gpu", action="store_true", help="measure although other compute processes are on the card (recorded; not calibration grade)")
        c.add_argument("--watch-interval", type=float, default=5.0, help="seconds between looks at who else is on the measured card while a GPU program runs; another job stops the stage (0: do not watch)")
        c.add_argument("--venue", help="free-text venue note recorded in the profile")

    c = sub.add_parser("compute", help="calibrate the local GPU's fused-MoE compute model")
    c.add_argument("--out", required=True, help="campaign directory (resumable)")
    c.add_argument("--card", help="card id (default: derived from the GPU name)")
    compute_options(c)
    c.set_defaults(func=_cmd_compute)

    b = sub.add_parser(
        "nvlink-box",
        help="calibrate a whole NVLink / NVSwitch machine: compute + fabric -> platform JSON",
        description="receipt, smoke, fabric captures on every card, the compute campaign of one card, a fabric recheck, "
        "the platform JSON, a load check and an archive; resumable (run the same command again).",
    )
    b.add_argument("--out", required=True, help="output directory (resumable); the platform JSON is <out>/<name>.json")
    b.add_argument("--card", required=True, help="card id of the profile, e.g. h200")
    b.add_argument("--name", help="platform name (default: <card>_nvlink_<world>x)")
    b.add_argument("--world", type=int, help="rank count (default: every visible card)")
    b.add_argument("--fabric-runs", type=int, default=3, help="independent captures the endpoint fit pools")
    b.add_argument("--fabric-rows", default="2,8,64,512", help="rows per edge of the fitted captures")
    b.add_argument("--holdout-rows", default="1024,2048,4096", help="rows per edge of the capture the fit never sees (empty to skip)")
    b.add_argument("--core-profile", default="qwen235b", help="model whose fused kernel is timed on every rank during the captures (empty to skip)")
    b.add_argument("--no-smoke", action="store_true", help="skip the two-minute smoke stage")
    b.add_argument("--only", help="comma list of stages to run now (receipt,smoke,fabric,compute,recheck,platform,check,archive)")
    b.add_argument("--description", help="description written into the platform JSON")
    compute_options(b)
    b.set_defaults(func=_cmd_nvlink_box)

    v = sub.add_parser("validate", help="dense out-of-sample gate of a card profile")
    v.add_argument("--card", required=True)
    v.add_argument("--profile", required=True)
    v.add_argument("--results", required=True, help="results directory with <tag>fused018_dense_time.jsonl")
    v.add_argument("--tag")
    v.add_argument("--dense-tag")
    v.add_argument("--shape", default="qwen235b")
    v.add_argument("--ks", default="8,32")
    v.add_argument("--dense-median-pct", type=float, default=5.0)
    v.add_argument("--dense-p90-pct", type=float, default=12.0)
    v.set_defaults(func=_cmd_validate)

    r = sub.add_parser("rebuild", help="re-derive the packaged card profiles from calib/data/ffn")
    r.add_argument("--data", help="data directory (default: the checkout's calib/data/ffn)")
    r.add_argument("--out", help="output directory (default: the packaged profiles/cards)")
    r.add_argument("--cards", nargs="*")
    r.set_defaults(func=_cmd_rebuild)

    f = sub.add_parser("fabric", help="interconnect calibration (NVLink endpoint model, PCIe host staging)")
    fs = f.add_subparsers(dest="fabric_command", required=True)
    for name, help_text in (
        ("nvlink-capture", "torchrun: time uniform / receive-hot all-to-all matrices"),
        ("nvlink", "fit the endpoint model from microcalibration files -> platform JSON"),
        ("numa", "group the local GPUs by host domain (receipt + CUDA_VISIBLE_DEVICES)"),
        ("pcie-capture", "torchrun: A2A phase scenarios under Nsight (NVTX ranges)"),
        ("pcie", "fit the host-staging rate from phase cases -> platform JSON"),
    ):
        fs.add_parser(name, help=help_text, add_help=False, description=f"{help_text}; every argument is passed to the module (use --help there)")
    e = fs.add_parser("pcie-extract", help="Nsight SQLite + capture JSON -> phase cases")
    e.add_argument("--sqlite", required=True)
    e.add_argument("--capture", required=True)
    e.add_argument("--output", required=True)
    f.set_defaults(func=_cmd_fabric)

    t = sub.add_parser("topology", help="declarative resource graphs")
    ts = t.add_subparsers(dest="topology_command", required=True)
    g = ts.add_parser("graph", help="write a resource-graph JSON of a family")
    g.add_argument("family", choices=("host_staging", "endpoint", "mesh2d"))
    g.add_argument("--output", required=True)
    g.add_argument("--name")
    g.add_argument("--world", type=int, help="rank count (host_staging, endpoint)")
    g.add_argument("--node-by-rank", help="host domain per rank (host_staging)")
    g.add_argument("--endpoint-bytes-per-ns", type=float, default=25.0)
    g.add_argument("--host-bytes-per-ns", type=float, help="leave unset to fit it")
    g.add_argument("--tx-bytes-per-ns", type=float)
    g.add_argument("--rx-bytes-per-ns", type=float)
    g.add_argument("--fabric-bytes-per-ns", type=float)
    g.add_argument("--with-fabric", action="store_true")
    g.add_argument("--rows", type=int, default=4)
    g.add_argument("--cols", type=int, default=4)
    g.add_argument("--link-bytes-per-ns", type=float, default=160.0)
    g.add_argument("--hop-ns", type=float, default=30.0)
    g.add_argument("--startup-ns", type=float, default=0.0)
    g.add_argument("--route", default="xy", choices=("xy", "yx", "balanced_xy_yx"))
    g.add_argument("--endpoint-map", help="JSON with tiles [[die,row,col],...] (default: packaged map or row-major)")
    g.add_argument("--links-only", action="store_true", help="no input-crossbar arbitration")
    g.set_defaults(func=_cmd_topology_graph)
    x = ts.add_parser("export", help="export a packaged platform's resource graph")
    x.add_argument("--platform", required=True)
    x.add_argument("--model", default="qwen235b")
    x.add_argument("--output", required=True)
    x.set_defaults(func=_cmd_topology_export)
    ft = ts.add_parser("fit", help="fit unknown capacity classes from phase cases")
    ft.add_argument("--graph", required=True)
    ft.add_argument("--cases", required=True)
    ft.add_argument("--output", required=True, help="graph JSON with the fitted classes")
    ft.add_argument("--report")
    ft.add_argument("--class", dest="classes", action="append", help="fit this class (repeatable; default: every class without capacity)")
    ft.add_argument("--fixed-iterations", type=int, default=3)
    ft.set_defaults(func=_cmd_topology_fit)
    vt = ts.add_parser("validate", help="error summary of a graph on phase cases")
    vt.add_argument("--graph", required=True)
    vt.add_argument("--cases", required=True)
    vt.add_argument("--report")
    vt.add_argument("--fixed-iterations", type=int, default=3)
    vt.set_defaults(func=_cmd_topology_validate)
    pt = ts.add_parser("platform", help="bind a graph and a card profile as a platform JSON")
    pt.add_argument("--graph", required=True)
    pt.add_argument("--card", required=True)
    pt.add_argument("--card-profile", required=True)
    pt.add_argument("--name", required=True)
    pt.add_argument("--output", required=True)
    pt.add_argument("--description")
    pt.add_argument("--solver", choices=("k3", "exact"), default="k3")
    pt.add_argument("--fixed-iterations", type=int, default=3)
    pt.add_argument("--inline", action="store_true", help="embed the graph in the platform JSON")
    pt.set_defaults(func=_cmd_topology_platform)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    if args.command == "fabric" and args.fabric_command != "pcie-extract":
        rest = list(extra)
        if rest and rest[0] == "--":
            rest = rest[1:]
        args.rest = rest
    elif extra:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    if args.command == "topology" and args.topology_command == "graph" and args.family != "mesh2d" and not args.world:
        parser.error("--world is required for this family")
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
