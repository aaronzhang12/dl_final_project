"""Exercise the real executor's threshold gate with deterministic simulator stubs."""
import ast,textwrap,types,unittest
from pathlib import Path
source=(Path(__file__).resolve().parents[1]/'scripts/episode.py').read_text()
main=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='main')
run=next(n for n in main.body if isinstance(n,ast.FunctionDef) and n.name=='run')
body=textwrap.dedent(ast.get_source_segment(source,run))
wrapper='''def exercise(kind,phase):
 step=0
 cfg=dict(kind=kind,cutoff=20)
 record=dict(commands=[])
 capture_steps=set()
 class Env:
  glass_x=0;glass_y=.42;glass_rotation=0
  def _step(self,command):self.glass_rotation+=command[2]
 env=Env()
 def observe(phase,capture):return dict(receiver=step*5)
'''+textwrap.indent(body,' ') + '''
 triggered=run([i*.001 for i in range(10)],phase)
 return step,triggered,record
'''
class Array(list):
 def tolist(self):return list(self)
namespace=dict(np=types.SimpleNamespace(array=Array));exec(wrapper,namespace)
class Feedback(unittest.TestCase):
 def test_cutoff_interrupts_pour(self):
  steps,triggered,record=namespace['exercise']('feedback','tilt');self.assertEqual(steps,4);self.assertTrue(triggered);self.assertEqual(record['feedback_trigger']['receiver'],20)
 def test_return_always_completes(self):
  steps,triggered,record=namespace['exercise']('feedback','return');self.assertEqual(steps,10);self.assertFalse(triggered)
 def test_open_loop_unchanged(self):
  steps,triggered,record=namespace['exercise']('pour','tilt');self.assertEqual(steps,10);self.assertFalse(triggered)
if __name__=='__main__':unittest.main()
