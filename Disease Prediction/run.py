import os
import sys
import webbrowser
from threading import Timer

def launch():
    print("============================================================")
    print("       ONCOPREDICT AI - DISEASE PREDICTION WEB APP          ")
    print("============================================================")
    print("Launching web server and redirecting browser to http://127.0.0.1:5050...")
    
    # Auto-open browser after 1.5 seconds
    Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:5050")).start()
    
    # Execute app.py
    os.system(f"{sys.executable} app.py")

if __name__ == "__main__":
    launch()
