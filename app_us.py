import os, runpy
os.environ["LOCKED_MARKET"] = "US Market"
runpy.run_path("app.py", run_name="__main__")
