import unittest
import sys
import io
import os
import warnings
warnings.filterwarnings('ignore')

# Ensure the project root is on sys.path and used as cwd,
# so that imports and test discovery work regardless of where the script is invoked.
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
os.chdir(_PROJECT_ROOT)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# Suppress all stderr noise
old_stderr = sys.stderr
sys.stderr = io.StringIO()

old_stdout = sys.stdout
sys.stdout = io.StringIO()

loader = unittest.TestLoader()
folder = sys.argv[1] if len(sys.argv) > 1 else 'tests'
suite = loader.discover(folder, pattern='*_tests.py')
runner = unittest.TextTestRunner(verbosity=2, stream=sys.stdout)
result = runner.run(suite)

captured = sys.stdout.getvalue()
sys.stderr = old_stderr
sys.stdout = old_stdout

# Write results to file
with open('test_results.txt', 'w') as f:
    f.write(f'Tests run: {result.testsRun}\n')
    f.write(f'Failures: {len(result.failures)}\n')
    f.write(f'Errors: {len(result.errors)}\n')
    for fi in result.failures:
        f.write(f'FAIL: {fi[0]}\n')
        f.write(fi[1][:500] + '\n')
    for e in result.errors:
        f.write(f'ERROR: {e[0]}\n')
        f.write(e[1][:500] + '\n')
    f.write(f'Result: {"PASSED" if result.wasSuccessful() else "FAILED"}\n')

# Print just the summary to stdout
print(f'Tests: {result.testsRun}, Failures: {len(result.failures)}, Errors: {len(result.errors)}, {"PASSED" if result.wasSuccessful() else "FAILED"}')
sys.exit(0 if result.wasSuccessful() else 1)
