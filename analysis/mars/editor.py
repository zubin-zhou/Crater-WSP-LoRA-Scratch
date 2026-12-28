"""Pure tensor-expression interpreter. Validation uses shapes only. No user code execution."""
import ast
import math
import re

UNARY = {'abs','sqrt','tanh','exp','sign','log1p','relu'}
BINARY = {'min','max','div','gt'}
REDUCE = {'mean':0,'sum':0,'high':0,'low':0,'rms':0,'rows':1,'cols':2,'spatial':(1,2)}
SCALAR = ('depth','v','large','gap','agree','shrink')
NAMES = ('x','a','c','n') + SCALAR

def need(ok, message):
    if not ok:
        raise ValueError(message)

def interpret(program, values=None, np=None):
    symbolic = values is None
    # Bits for donor, row and column. All dimensions are either singleton or full.
    env = dict.fromkeys(SCALAR,0)
    env.update(x=7,a=1,c=1,n=1)
    if not symbolic:
        env = values.copy()
    need(type(program) is str and 0 < len(program) <= 2400 and
         re.fullmatch(r'[A-Za-z0-9_ .,+*()\n=\-]+',program),'syntax')
    lines = [s.strip() for s in program.splitlines() if s.strip()]
    need(1 <= len(lines) <= 24, 'lines')
    count = 0
    def calc(node):
        nonlocal count
        if isinstance(node,ast.Name):
            need(node.id in env, 'unknown variable')
            return env[node.id]
        if isinstance(node,ast.Constant):
            need(type(node.value) in (int,float) and 0<=node.value<=32, 'number')
            return 0 if symbolic else float(node.value)
        count += 1
        need(count<=128,'operation budget')
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub):
            k,args = 'neg',[node.operand]
        elif isinstance(node,ast.BinOp) and type(node.op) in (ast.Add,ast.Sub,ast.Mult):
            k,args = {ast.Add:'add',ast.Sub:'sub',ast.Mult:'mul'}[type(node.op)],[node.left,node.right]
        elif isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and not node.keywords:
            k,args = node.func.id,node.args
            need(k in UNARY|BINARY|REDUCE.keys(), 'operator')
        else:
            raise ValueError('expression')
        need(len(args)==(2 if k in BINARY|{'add','sub','mul'} else 1),'arity')
        u=calc(args[0])
        if len(args)==2:
            b=calc(args[1])
            if symbolic:
                return u|b
            if k=='div':
                z=u / np.where(b<0,np.minimum(b,-1e-6),np.maximum(b,1e-6))
            elif k=='gt':
                z=np.asarray(np.greater(u,b),dtype=np.float64)
            else:
                z={'add':np.add,'sub':np.subtract,'mul':np.multiply,'min':np.minimum,'max':np.maximum}[k](u,b)
        elif k in REDUCE:
            if symbolic:
                return u & ~{'rows':2,'cols':4,'spatial':6}.get(k,1)
            z=np.asarray(u).reshape((1,1,1)) if np.ndim(u)==0 else u
            fn={'high':np.max,'low':np.min,'sum':np.sum}.get(k,np.mean)
            if k=='rms':
                z=np.sqrt(np.mean(z*z,axis=0,keepdims=True))
            else:
                z=fn(z,axis=REDUCE[k],keepdims=True)
        elif symbolic:
            return u
        elif k=='exp':
            z=np.exp(np.clip(u,-12,12))
        elif k=='relu':
            z=np.maximum(0.,u)
        elif k in ('sqrt','log1p'):
            z=getattr(np,k)(np.maximum(0.,u))
        else:
            z={'neg':np.negative,'abs':np.abs,'tanh':np.tanh,'sign':np.sign}[k](u)
        return np.clip(z,-1e4,1e4)
    for j,line in enumerate(lines):
        try:
            stmt=ast.parse(line,mode='exec').body[0]
        except (SyntaxError,RecursionError,IndexError) as exc:
            raise ValueError('parse') from exc
        need(isinstance(stmt,ast.Assign) and len(stmt.targets)==1 and isinstance(stmt.targets[0],ast.Name),'assignment')
        key=stmt.targets[0].id
        need(key not in env and (key=='delta' if j==len(lines)-1 else re.fullmatch('t[0-9]{1,2}',key)), 'target')
        env[key]=calc(stmt.value)
    if symbolic:
        need(env['delta']==6,'expected 1 x H x W output')
    return env['delta']

def validate(program):
    interpret(program)

def edit(program, donors, ap, layer, projection, budget):
    """Return additive Q or V edit, in the same units as the donor deltas."""
    import numpy as np
    validate(program)
    x=np.asarray(donors,dtype=np.float64)
    ap=np.asarray(ap,dtype=np.float64)
    need(x.ndim==3 and x.shape[0]==3 and min(x.shape[1:])>1 and np.isfinite(x).all(),'donor matrices')
    need(ap.shape==(3,) and np.isfinite(ap).all() and np.all((0<=ap)&(ap<=1)),'AP')
    need(layer in range(12) and projection in ('Q','V') and budget in (12,96),'context')
    norms=np.sqrt(np.sum(x*x,axis=(1,2)))
    if norms.max()==0:
        return np.zeros_like(x[0])
    avg=norms.mean()
    unit=x/np.where(norms>0,norms,1)[:,None,None]
    flat=unit.reshape(3,-1)
    cos=flat@flat.T
    np.fill_diagonal(cos,0)
    c=cos.sum(1)/2
    a=ap/(ap.max() or 1.)
    scale=avg/math.sqrt(x.shape[1]*x.shape[2])
    env=dict(x=x/scale,a=a[:,None,None],c=c[:,None,None],n=(norms/avg)[:,None,None],
             depth=layer/11.,v=float(projection=='V'),large=float(budget==96),
             gap=float(np.diff(np.sort(a)[1:])[0]),agree=float(c.mean()),
             shrink=float(np.linalg.norm(x.mean(0))/avg))
    result=interpret(program,env,np)[0]*scale
    norm=np.linalg.norm(result)
    need(result.shape==x.shape[1:] and np.isfinite(norm),'finite edit')
    return result*min(1.,1.5*norms.max()/(norm or 1.))
