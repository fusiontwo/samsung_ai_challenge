"""Join same-host streaming clocks and preserve request-level timing identities."""
import argparse
import json
from pathlib import Path


def milliseconds(end, start):
    return None if end is None or start is None else (end - start) / 1e6


def read_server(run):
    records = {"core": {}, "api": {}, "sse": {}}
    prefix = "[stream-clock] "
    log = run / "server.log"
    if log.exists():
        for line in log.read_text(errors="replace").splitlines():
            if prefix not in line:
                continue
            record = json.loads(line.split(prefix, 1)[1])
            if record["stage"] in records:
                records[record["stage"]][record["id"]] = record
    return records


def server_tail(client, events, api_events, frames):
    """Partition first text through completion using the final token's ordered handoffs."""
    if not events or not api_events or not frames:
        return None
    engine, api, frame = events[-1], api_events[-1], frames[-1]
    if engine['engine_output_ns'] != api['engine_output_ns'] or not frame[3]:
        return None
    ipc_out, ipc_in = engine.get('ipc_out_ns'), api['ipc_receive_ns']
    checkpoints = [
        ('engine_token_pending_ms', engine['engine_output_ns']),
        ('engine_to_ipc_send_ms', ipc_out[-1] if ipc_out else None),
        ('ipc_delivery_and_decode_ms', ipc_in[-1] if ipc_in else None),
        ('api_process_ms', api['processor_ns'][-1]),
        ('api_to_done_frame_ms', frame[1]),
        ('asgi_send_ms', frame[2]),
        ('socket_and_client_eof_ms', client['eof_ns']),
        ('eof_to_completion_ms', client['done_ns']),
    ]
    first = client['first_text_ns']
    if first is None or any(stamp is None for _, stamp in checkpoints):
        return None
    result = {}
    prev = first
    for key, stamp in checkpoints:
        # A receiver can start before the sender's call returns. Assign any overlap once.
        end = max(prev, stamp)
        result[key] = milliseconds(end, prev)
        prev = end
    return result


def report(run):
    server = read_server(run)
    output = []
    for client in json.loads((run / "stream_probe.json").read_text()):
        id_ = client["response_id"]
        first, done = client["first_text_ns"], client["done_ns"]
        n = client["client_output_tokens"]
        span = milliseconds(done, first)
        row = {"id": client["id"], "phase": client["label"], "response_id": id_,
               "client_output_tokens": n, "ttft_ms": milliseconds(first, client["sent_ns"]),
               "client_span_ms": span, "tpot_ms": span / (n - 1) if span is not None and n > 1 else None,
               "client_eof_to_done_ms": milliseconds(done, client["eof_ns"]),
               "client_chunk_count": len(client["lines"]),
               "background_running": client.get("background_running")}
        if id_:
            cores = [r for k, r in server["core"].items() if k == id_ or k.startswith(id_ + "-")]
            apis = [r for k, r in server["api"].items() if k == id_ or k.startswith(id_ + "-")]
            sse = server["sse"].get(id_)
            row["trace_matches"] = {"core": len(cores), "api": len(apis), "sse": int(sse is not None)}
            if len(cores) == len(apis) == 1:
                events = cores[0]["events"]
                stamps = [e["engine_output_ns"] for e in events]
                row.update(engine_span_ms=milliseconds(stamps[-1], stamps[0]),
                           engine_to_first_text_ms=milliseconds(first, stamps[0]),
                           last_engine_to_completion_ms=milliseconds(done, stamps[-1]),
                           engine_token_ids=[t for e in events for t in e["ids"]],
                           core_events=events, api_events=apis[0]["events"], handoffs=apis[0]["handoffs"])
            if sse and (frames := sse["frames"]):
                row["sse_frames"] = frames
                row["last_asgi_send_ms"] = milliseconds(frames[-1][2], frames[-1][1])
                row["last_asgi_to_client_eof_ms"] = milliseconds(client["eof_ns"], frames[-1][2])
                row["after_first_text_ms"] = server_tail(client, row.get("core_events"),
                                                        row.get("api_events"), frames)
        output.append(row)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps({p.name: report(p) for p in args.runs}, indent=2) + "\n")


if __name__ == "__main__":
    main()
