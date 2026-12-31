from pathlib import Path
import subprocess as sp,shlex,re
def link(pool=False):
    mode='pool' if pool else 'x'
    obj=mode+'.o'
    hip=mode+'.hip'
    program='maya-'+mode
    driver='poolbench' if pool else 'xb'
    return mode,obj,hip,program,driver

import sys
if sys.argv[1:] != ['pool']:
    raise SystemExit('Run python3 xbuild.py pool in a scratch directory beside project-maya')
pool=True
mode,obj,hip,program,driver=link(pool)
p=Path.cwd()
root=p.parent/'project-maya'
build=root/'build-ds4'
cm=build/'CMakeFiles/maya-ds4.dir'
src=root/'src/ds4'
def flags(lang):
    return [word for line in (cm/'flags.make').read_text().splitlines() if line.startswith(tuple(lang+key for key in ('_DEFINES =','_INCLUDES =','_FLAGS ='))) for word in shlex.split(line.split('=',1)[1])]+['-I'+str(src)]
text=(root/'third_party/llama.cpp/ggml/src/ggml-common.h').read_text().split('GGML_TABLE_BEGIN(uint64_t, iq2xxs_grid, 256)')[1].split('GGML_TABLE_END')[0]
grid=[int(v,16) for v in re.findall(r'0x[0-9a-fA-F]+',text)]
assert len(grid)==256
def signed(v,b):
    b|=(b.bit_count()&1)<<7
    return sum((((v>>(8*i))*(-1 if b>>i&1 else 1))&255)<<(8*i) for i in range(8))
Path('signed_grid.inc').write_text('__device__ static const unsigned long long signed_grid[]={'+',\n'.join(hex(signed(v,b))+'ull' for b in range(128) for v in grid)+'};\n')
prefix=(src/'ds4_iq.cu').read_text().split('constexpr int kGuRW =')[0]
symbols=['_ZN4maya3ds44gguf2iq'+key+'ERKNS2_4ArgsEiiP12ihipStream_t' for key in ('4down','7gate_up')]
code=Path('pool.inc' if pool else 'xxs.inc').read_text().replace('_DOWN(', '_'+symbols[0]+'(').replace('_GATE(', '_'+symbols[1]+'(')
Path(hip).write_text(prefix+'\n#include "'+str(src/'ds4_iq1s_rdna3.inc')+'"\n'+code)
sp.run(['/opt/rocm/llvm/bin/clang++',*flags('HIP'),'-c',hip,'-o',obj],check=True)
args=[a for a in shlex.split((cm/'link.txt').read_text()) if '--dependency-file=' not in a]+[str(p/obj)]+['-Wl,--wrap='+s for s in symbols]
args[args.index('-o')+1]=str(p/program)
sp.run(args,cwd=build,check=True)
bench=Path('bench.cpp').read_text().replace('256*50','256*66').replace('i+=50','i+=66').replace('j<50','j<66').replace('kIQ1_S','kIQ2_XXS').replace('dn:{0,1}','dn:{1}')
if pool:
    bench=Path('bench.cpp').read_text().replace('a,G,count?count:6','a,36,6')
    assert 'a,36,6' in bench
Path('xb.cpp').write_text(bench)
sp.run(['g++',*flags('CXX'),'-c','xb.cpp','-o','xb.o'],check=True)
args=[str(p/'xb.o') if a.endswith('/ds4_main.cpp.o') else a for a in args]
args[args.index('-o')+1]=str(p/driver)
sp.run(args,cwd=build,check=True)
