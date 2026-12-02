"""Fetch pinned UDPipe resources, verify Git blob identity and release metadata."""
import hashlib
import subprocess
import time
from urllib.request import Request, urlopen
from sources import HERE, ROOT, write, digest

EXT = ROOT / "assets" / HERE.name
REVISION = "17d6bbfb7f138f9ba2cf04692f15d892becf0246"
REPOSITORY = "https://github.com/jwijffels/udpipe.models.ud.2.5.git"
PREFIX = "inst/udpipe-ud-2.5-191206/"
MODELNAME = "latin-proiel-ud-2.5-191206.udpipe"


def fetch(url, target):
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent":"colometry-model-reproduction"}),timeout=45) as src:
                data = src.read()
            if not data:
                raise OSError("empty download")
            target.write_bytes(data)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2)


def main():
    EXT.mkdir(parents=True,exist_ok=True)
    gitdir = EXT/"udpipe-models-tree.git"
    if not gitdir.exists():
        subprocess.run(["git","init","--bare","--quiet",str(gitdir)],check=True)
    def git(*args):
        return subprocess.check_output(["git","--git-dir",str(gitdir),*args],text=True).strip()
    if subprocess.run(["git","--git-dir",str(gitdir),"cat-file","-e",REVISION],
                      stderr=subprocess.DEVNULL).returncode:
        git("fetch","--quiet","--no-tags","--depth=1","--filter=blob:none",REPOSITORY,REVISION)
    outputs = {}
    for name in ("README",MODELNAME):
        p = EXT/name
        repo_path = PREFIX+name
        expect = git("rev-parse",REVISION+":"+repo_path)
        url = "https://raw.githubusercontent.com/jwijffels/udpipe.models.ud.2.5/"+REVISION+"/"+repo_path
        def blob():
            return git("hash-object",str(p))
        if not p.exists() or blob()!=expect:
            temp=p.with_suffix(p.suffix+".partial")
            fetch(url,temp)
            actual=git("hash-object",str(temp))
            if actual!=expect:
                raise ValueError(f"Git blob mismatch: {actual} / {expect}")
            temp.replace(p)
        assert blob()==expect
        outputs[name]=dict(url=url,git_blob_sha1=expect,sha256=digest(p),bytes=p.stat().st_size)
    assert "CC BY-NC-SA" in (EXT/"README").read_text(encoding="utf-8")
    write(EXT/"model_source.json",dict(release="UDPipe 1 UD 2.5 191206",source="https://ufal.mff.cuni.cz/udpipe/1/models",
          official_deposit="https://hdl.handle.net/11234/1-3131",mirror_revision=REVISION,
          licence="CC BY-NC-SA 4.0",files=outputs))
    print(outputs[MODELNAME],flush=True)


if __name__=="__main__":
    main()
