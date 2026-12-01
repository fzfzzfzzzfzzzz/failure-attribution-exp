"""Separate model execution, offline computation and partial checkpoint deployment."""
import argparse
from collections import Counter
import json
from pathlib import Path
from fa_exp.io import read_json,write_json,sha256_file

TYPES={'completed_model_calls':'completed_model_run','completed_program_execution':'completed_program_run',
       'stopped_with_error':'failed_execution_attempt','completed_offline_graph_reranking':'reported_offline_completion',
       'completed_three_shards_for_transfer':'partial_checkpoint_transfer_completed',
       'completed_first_shard_for_transfer':'partial_checkpoint_transfer_completed',
       'completed_checkpoint_files_verified':'verified_checkpoint_download',
       'running_checkpoint_download':'active_checkpoint_download',
       'download_stopped_for_external_gpu_work':'deferred_checkpoint_download',
       'download_monitor_failed':'failed_checkpoint_download_attempt',
       'failed_checkpoint_download':'failed_checkpoint_download_attempt',
       'failed_download':'failed_checkpoint_download_attempt',
       'download_timeout':'failed_checkpoint_download_attempt'}


def main(snapshot,output):
    report=read_json(snapshot);rows=[{**r,'status_type':TYPES.get(r['status'],'unclassified_status_requires_review')} for r in report['runs']]
    result=dict(parent_snapshot_sha256=sha256_file(snapshot),source_sha256=sha256_file(__file__),
        status_types=dict(Counter(r['status_type'] for r in rows)),runs=rows,
        prediction_seal_failures=report['prediction_seal_failures'],missing_plan_for_completed_run=report['missing_plan_for_completed_run'],cleanup_issues=report['cleanup_issues'],
        correction='The old failed_runs counter counted every non-model/program-completed status as failure, including successful offline ranking and partial checkpoint transfer. Preserve that raw snapshot, use explicit types here. Offline/deployment completion is not an inference result.',
        scope=report['scope'])
    if output.exists():raise FileExistsError(output)
    write_json(output,result);print(json.dumps({k:v for k,v in result.items() if k!='runs'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.snapshot,a.output)
