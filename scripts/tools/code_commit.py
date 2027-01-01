"""The commit that a run of the night shift and its tests stands for: the newest one that changed more than documents. An update with text alone starts
nothing of them over (#108)."""
import subprocess

TEXT = (":(exclude)docs", ":(exclude)research_notes", ":(exclude)logs", ":(exclude)reports", ":(exclude).github", ":(exclude,glob)**/*.md")


def code_commit(root):
    """its first 12 characters; "unknown": git cannot say"""
    r = subprocess.run(["git", "-C", root, "log", "-1", "--format=%H", "--", ".", *TEXT], capture_output=True, text=True)
    return r.stdout.strip()[:12] or "unknown"
