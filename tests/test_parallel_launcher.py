"""CPU-only scheduler tests: mock the GPU worker, not the scheduler."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location('run_stage', Path(__file__).resolve().parents[1]/'scripts/run_stage.py')
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


class ParallelLauncherTests(unittest.TestCase):
    def run_mock(self, modes, fail='', limit=4):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            pilot = base/'mock.sh'
            pilot.write_text('''set -eu
[[ "$RUN_PHASE" == models && "$DEVICE" == cuda ]]
echo "gpu=$CUDA_VISIBLE_DEVICES mode=$MODES seed=$SEEDS"
sleep 0.1
if [[ "$MODES" == "$FAIL_MODE" ]]; then exit 9; fi
''')
            env = dict(os.environ, FAIL_MODE=fail)
            with patch.object(launcher, 'PILOT', pilot):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, 'Worker failures'):
                        launcher.run_parallel(env, base, [17], modes, ['0','1'], limit)
                else:
                    launcher.run_parallel(env, base, [17], modes, ['0','1'], limit)
            jobs = json.loads((base/'parallel_status.json').read_text())['jobs']
            for job in jobs:
                log = (base/job['log']).read_text()
                self.assertIn(f"gpu={job['gpu']} mode={job['mode']} seed=17", log)
            return jobs

    def test_balanced_v14(self):
        with patch.dict(os.environ,{'TFWM_BALANCE':'1'}):
            jobs=self.run_mock(['m0','m1','m2','m3'],limit=4)
        self.assertEqual([j['gpu'] for j in jobs],['0','1','0','1'])

    def test_five_per_gpu_queue(self):
        jobs = self.run_mock(['m'+str(i) for i in range(12)], limit=5)
        self.assertEqual([j['gpu'] for j in jobs[:10]],['0']*5+['1']*5)
        self.assertTrue(all(j['status']=='complete' and j['elapsed_s']>0 for j in jobs))
    def test_binding_4_plus_3(self):
        modes = launcher.PRESETS['binding'][0].split()
        jobs = self.run_mock(modes)
        self.assertEqual([j['gpu'] for j in jobs], ['0']*4+['1']*3)
        self.assertTrue(all(j['status']=='complete' for j in jobs))

    def test_failure_is_recorded_other_jobs_finish(self):
        jobs = self.run_mock(['a','b','c','d','e'], fail='b', limit=2)
        self.assertEqual([j['status'] for j in jobs], ['complete','failed','complete','complete','complete'])
        self.assertEqual(jobs[1]['returncode'], 9)


    def test_full_parallel_phases_and_output_check(self):
        self.mock_phases(False)

    def test_full_matched_phases_and_fixed_seed(self):
        self.mock_phases(True)

    def mock_phases(self,matched):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, base = root/'data', root/'run'
            data.mkdir()
            (data/'manifest.json').write_text(json.dumps({'splits': {'test_id': [1], 'test_ood': [1]}}))
            pilot = root/'mock.sh'
            pilot.write_text('''set -eu
case "$RUN_PHASE" in
prepare)
  mkdir -p "$BASE/toy"
  touch "$BASE/toy/manifest.json"
  echo prepare >> "$BASE/phases.txt";;
models)
  test -f "$BASE/toy/manifest.json"
  d="$BASE/seed_$SEEDS/$MODES"
  mkdir -p "$d/train" "$d/test_id" "$d/test_ood" "$d/reactive_toy"
  if [[ "$RUN_MATCHED" == 1 ]]; then
    [[ "$EVAL_SEED" == 17 ]]
    mkdir -p "$d/matched/shape_contrast"
    touch "$d/matched/shape_contrast/metrics.json" "$d/matched/shape_contrast/scenes.csv"
  fi
  touch "$d/train/best.pt" "$d/train/latest.pt" "$d/train/history.jsonl"
  for s in test_id test_ood reactive_toy; do touch "$d/$s/metrics.json" "$d/$s/scenes.csv"; done;;
compare)
  test "$(find "$BASE" -name best.pt | wc -l)" -eq 7
  echo compare >> "$BASE/phases.txt";;
*) exit 8;;
esac
''')
            args = ['run_stage.py', '--stage', 'binding', '--data', str(data), '--base', str(base), '--gpus', '0', '1']
            if matched:args+=['--matched','--eval-seed','17']
            old_cwd = os.getcwd()
            try:
                with patch.object(launcher, 'PILOT', pilot), patch.object(sys, 'argv', args), patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0,1'}):
                    launcher.main()
            finally:
                os.chdir(old_cwd)
            self.assertEqual((base/'phases.txt').read_text().splitlines(), ['prepare','compare'])
            self.assertEqual(json.loads((base/'launch_status.json').read_text()), {'status':'complete','expected_files':77 if matched else 63})

if __name__ == '__main__':
    unittest.main()
