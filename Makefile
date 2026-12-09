.PHONY: test demo bench fault-replay shadow-demo serve

test:
	PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=src python3 -m cone_crush_align.cli demo

bench:
	PYTHONPATH=src python3 -m cone_crush_align.cli bench --items 1500 --batch-size 50

fault-replay:
	PYTHONPATH=src python3 -m cone_crush_align.cli fault-replay

shadow-demo:
	PYTHONPATH=src python3 -m cone_crush_align.cli shadow-demo --batches 8 --readings 1000

serve:
	PYTHONPATH=src python3 -m cone_crush_align.cli serve --host 0.0.0.0 --port 8000
