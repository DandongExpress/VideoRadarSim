#!/usr/bin/env python3
"""Put your videos into the folder videos/ and run:  python run.py"""
import sys

from videoradar.cli import main

if __name__ == '__main__':
    main(['run', *sys.argv[1:]])
