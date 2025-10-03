import os
import sys

venv_path = os.path.join(os.path.dirname(__file__), 'zembed_env')
site_packages = os.path.join(venv_path, 'lib', 'python3.8', 'site-packages')
sys.path.insert(0, site_packages)

from app import App as application
