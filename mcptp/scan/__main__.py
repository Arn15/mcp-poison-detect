"""python -m mcptp.scan ... (same as the mcp-poison-scan command)."""
import sys

from .cli import main

sys.exit(main())
