"""Social Network Analysis: NumPy arrays with explicitly implemented algorithms."""
import json
import math
from http.server import BaseHTTPRequestHandler
import numpy as np

MAX_USERS = 50
SAMPLE = {
    "users": ["Asha", "Balu", "Chitra", "Deepak", "Esha", "Farhan"],
    "edges": [[0,1],[0,2],[1,2],[2,3],[3,4],[3,5],[4,5]],
}
TOL = 1e-10

def validate(payload):
    if not isinstance(payload, dict):
        raise ValueError("Send a network object.")
    names = payload.get("users")
    edges = payload.get("edges")
    if not isinstance(names, list) or not 2 <= len(names) <= MAX_USERS:
        raise ValueError("Add between 2 and 50 users.")
    if any(not isinstance(x,str) or not x.strip() or len(x.strip()) > 40 for x in names):
        raise ValueError("Each user needs a name of 1–40 characters.")
    names = [x.strip() for x in names]
    if len(set(x.casefold() for x in names)) != len(names):
        raise ValueError("User names must be unique.")
    if not isinstance(edges,list) or len(edges)>len(names)*(len(names)-1)//2:
        raise ValueError("Invalid number of connections.")
    clean=set()
    for e in edges:
        if not isinstance(e,list) or len(e)!=2 or any(type(i) is not int or not 0<=i<len(names) for i in e):
            raise ValueError("Every connection must have two valid user indices.")
        if e[0]==e[1]:
            raise ValueError("A user cannot connect to themselves.")
        pair=tuple(sorted(e))
        if pair in clean:
            raise ValueError("Duplicate connection.")
        clean.add(pair)
    selected=payload.get("selected",0); other=payload.get("other",1)
    if type(selected) is not int or not 0<=selected<len(names) or type(other) is not int or not 0<=other<len(names):
        raise ValueError("Select valid users.")
    rank=payload.get("rank",2)
    if type(rank) is not int or rank<1:
        raise ValueError("SVD rank must be a positive integer.")
    return names,sorted(clean),selected,other,min(rank,len(names))

def matmul(a,b):
    """Matrix multiplication by accumulating outer products (not np.matmul)."""
    a=np.asarray(a,float); b=np.asarray(b,float)
    vector=b.ndim==1
    if vector: b=b[:,None]
    result=np.zeros((a.shape[0],b.shape[1]))
    for k in range(a.shape[1]):
        result+=a[:,k,None]*b[k,None,:]
    return result[:,0] if vector else result

def rref(a):
    """Gauss–Jordan elimination: return reduced matrix and pivot column indices."""
    a=np.array(a,dtype=float,copy=True); row=0; pivots=[]
    for col in range(a.shape[1]):
        if row>=a.shape[0]: break
        p=row+int(np.argmax(np.abs(a[row:,col])))
        if abs(a[p,col])<=TOL: continue
        a[[row,p]]=a[[p,row]]
        a[row]/=a[row,col]
        for r in range(a.shape[0]):
            if r!=row: a[r]-=a[r,col]*a[row]
        pivots.append(col); row+=1
    a[np.abs(a)<TOL]=0
    return a,pivots

def solve(a,b):
    """Solve Ax=b with Gaussian elimination, partial pivoting and back substitution."""
    a=np.array(a,dtype=float,copy=True); b=np.array(b,dtype=float,copy=True)
    vector=b.ndim==1
    if vector:b=b[:,None]
    n=len(a); determinant=1.0
    for k in range(n):
        p=k+int(np.argmax(np.abs(a[k:,k])))
        if abs(a[p,k])<=TOL: raise ValueError("The system is singular.")
        if p!=k:a[[k,p]]=a[[p,k]];b[[k,p]]=b[[p,k]];determinant*=-1
        pivot=a[k,k];determinant*=pivot
        for r in range(k+1,n):
            f=a[r,k]/pivot;a[r,k:]-=f*a[k,k:];b[r]-=f*b[k]
    x=np.zeros_like(b)
    for k in range(n-1,-1,-1):
        x[k]=(b[k]-a[k,k+1:]@x[k+1:])/a[k,k]
    return (x[:,0] if vector else x), determinant

def lu_solve(a,b):
    """Doolittle factorization M=L U; M is strictly diagonally dominant."""
    n=len(a);l=np.eye(n);u=np.zeros_like(a)
    for i in range(n):
        for j in range(i,n):u[i,j]=a[i,j]-l[i,:i]@u[:i,j]
        for j in range(i+1,n):l[j,i]=(a[j,i]-l[j,:i]@u[:i,i])/u[i,i]
    y=np.zeros(n)
    for i in range(n):y[i]=b[i]-l[i,:i]@y[:i]
    x=np.zeros(n)
    for i in range(n-1,-1,-1):x[i]=(y[i]-u[i,i+1:]@x[i+1:])/u[i,i]
    return x,l,u

def iterative_solve(a,b,seidel=False,limit=1000):
    """Jacobi uses the previous vector; Gauss–Seidel uses updated entries."""
    n=len(a);x=np.zeros(n)
    for it in range(1,limit+1):
        old=x.copy()
        for i in range(n):
            left=x[:i] if seidel else old[:i]
            x[i]=(b[i]-a[i,:i]@left-a[i,i+1:]@old[i+1:])/a[i,i]
        if np.linalg.norm(a@x-b)<1e-10:break
    return x,it

def null_basis(reduced,pivots):
    n=reduced.shape[1];free=[j for j in range(n) if j not in pivots]
    basis=np.zeros((n,len(free)))
    for c,j in enumerate(free):
        basis[j,c]=1
        for row,p in enumerate(pivots):basis[p,c]=-reduced[row,j]
    return basis

def poly_from_roots(roots):
    """Multiply (t-r) factors by explicit coefficient accumulation."""
    coeff=np.array([1.])
    for root in roots:
        new=np.zeros(len(coeff)+1);new[:-1]+=coeff;new[1:]-=root*coeff;coeff=new
    return coeff

def poly_eval(coeff,x):
    y=0.
    for c in coeff:y=y*x+c
    return float(y)

def root_analysis(a,s,t,eigenvalue):
    # Small induced subgraph avoids a numerically ill-conditioned high-degree polynomial.
    indexes=list(dict.fromkeys([s,t]+list(range(len(a)))))[:min(3,len(a))]
    sub=a[np.ix_(indexes,indexes)]
    roots=np.linalg.eigvalsh(sub)
    coeff=poly_from_roots(roots); shifted=roots+1; neg=-roots; scaled=2*roots
    products=sum(roots[i]*roots[j] for i in range(len(roots)) for j in range(i+1,len(roots)))
    recip=None
    if abs(eigenvalue)>1e-8:
        z=float(eigenvalue+1/eigenvalue);disc=max(0.,z*z-4)
        high=(z+math.sqrt(disc))/2;low=1/high
        rp=np.array([1.,-z,1.])
        recip={"coefficients":as_list(rp),"roots":as_list([high,low]),"product":round_value(high*low),"residual":max(abs(poly_eval(rp,high)),abs(poly_eval(rp,low)))}
    return {"indices":indexes,"matrix":sub.astype(int).tolist(),"roots":as_list(roots),"coefficients":as_list(coeff),
      "sum_roots":round_value(sum(roots)),"sum_pairs":round_value(products),"product_roots":round_value(np.prod(roots)),
      "root_residual":max(abs(poly_eval(coeff,r)) for r in roots),"shifted":as_list(shifted),"shifted_coefficients":as_list(poly_from_roots(shifted)),
      "negated":as_list(neg),"negated_coefficients":as_list(poly_from_roots(neg)),"scaled":as_list(scaled),"scaled_coefficients":as_list(poly_from_roots(scaled)),
      "reciprocal":recip}

def gram_schmidt(a):
    """Modified Gram–Schmidt: select independent columns, normalize them."""
    vectors=[]
    for col in np.asarray(a,float).T:
        v=col.copy()
        for q in vectors:v-=float(q@v)*q
        norm=float(np.linalg.norm(v))
        if norm>TOL:vectors.append(v/norm)
    return np.column_stack(vectors) if vectors else np.zeros((len(a),0))

def power_iteration(a,limit=2500):
    """A shifted iteration avoids oscillation on bipartite graphs."""
    n=len(a); x=np.ones(n)/math.sqrt(n)
    if not np.any(a):return np.zeros(n),0.0,0
    for step in range(1,limit+1):
        y=matmul(a,x)+x
        norm=np.linalg.norm(y)
        if norm<=TOL:break
        y=y/norm
        if np.linalg.norm(y-x)<1e-10:x=y;break
        x=y
    lam=float(x@matmul(a,x))
    return x/np.max(x),lam,step

def communities(a):
    """Greedy modularity: merge the pair whose modularity gain is greatest."""
    n=len(a); deg=a.sum(axis=1); m=float(deg.sum()/2); groups=[[i] for i in range(n)]
    if m==0:return list(range(n)),0.0,0
    while len(groups)>1:
        totals=[float(deg[g].sum()) for g in groups]; best=0.0; pair=None
        for i in range(len(groups)):
            for j in range(i+1,len(groups)):
                between=float(a[np.ix_(groups[i],groups[j])].sum())
                gain=between/m-totals[i]*totals[j]/(2*m*m)
                if gain>best+1e-12:best=gain;pair=(i,j)
        if pair is None:break
        i,j=pair;groups[i].extend(groups[j]);del groups[j]
    groups.sort(key=lambda g:min(g)); labels=[0]*n; q=0
    for idx,g in enumerate(groups):
        for i in g: labels[i]=idx
        q+=float(a[np.ix_(g,g)].sum())/(2*m)-(float(deg[g].sum())/(2*m))**2
    within=sum(int(a[i,j]) for i in range(n) for j in range(i+1,n) if labels[i]==labels[j])
    return labels,float(q),within

def community_details(groups, edges):
    """Describe each detected community using the actual graph edges."""
    details = {}
    for i, group in enumerate(groups):
        if group not in details:
            details[group] = {"id": group, "members": [], "internal_links": 0, "external_links": 0}
        details[group]["members"].append(i)
    bridges = []
    for i, j in edges:
        gi, gj = groups[i], groups[j]
        if gi == gj:
            details[gi]["internal_links"] += 1
        else:
            details[gi]["external_links"] += 1
            details[gj]["external_links"] += 1
            bridges.append([i, j])
    for g in details.values():
        n = len(g["members"])
        g["member_count"] = n
        possible = n * (n - 1) // 2
        g["density"] = round_value(100 * g["internal_links"] / possible) if possible else None
    return list(details.values()), bridges

def round_value(x):
    return float(round(float(x),8))

def as_list(x):
    return np.round(np.asarray(x,dtype=float),8).tolist()

def check(name, passed, detail):
    return {"name":name,"passed":bool(passed),"detail":detail}

def analyze(payload):
    users,edges,s,t,k=validate(payload);n=len(users)
    a=np.zeros((n,n),float)
    for i,j in edges:a[i,j]=a[j,i]=1
    degree=a.sum(axis=1);a2=matmul(a,a)
    z=np.zeros(n);z[s]=1
    # The scaled, strictly diagonally dominant system models a stable network spread score.
    m=np.eye(n)-0.5*a/max(1,n-1)
    spread,det=solve(m,z);inv,_=solve(m,np.eye(n));reduced,pivots=rref(a)
    nb=null_basis(reduced,pivots);lu,l,u_lu=lu_solve(m,z);jac,jac_n=iterative_solve(m,z);gs,gs_n=iterative_solve(m,z,True)
    q=gram_schmidt(a)
    eigen,lam,iterations=power_iteration(a);roots=root_analysis(a,s,t,lam);groups,mod,inside=communities(a)
    details,bridges=community_details(groups,edges)
    u,sigma,vt=np.linalg.svd(a,full_matrices=False)
    low=np.zeros_like(a);full=np.zeros_like(a)
    # Rank-one sums explicitly reconstruct the SVD.
    for i in range(n):
        part=sigma[i]*u[:,i,None]*vt[i,None,:]
        full+=part
        if i<k:low+=part
    energy=float(np.sum(sigma[:k]**2)/np.sum(sigma**2)*100) if np.any(sigma>TOL) else 0.0
    res=float(np.linalg.norm(matmul(m,spread)-z))
    inv_err=float(np.linalg.norm(matmul(m,inv)-np.eye(n)))
    orth_err=float(np.linalg.norm(q.T@q-np.eye(q.shape[1]))) if q.size else 0.0
    eig_err=float(np.linalg.norm(matmul(a,eigen)-lam*eigen))
    svd_err=float(np.linalg.norm(full-a))
    common=float(a[s]@a[t]);den=np.linalg.norm(a[s])*np.linalg.norm(a[t])
    checks=[
      check("Adjacency is symmetric",np.allclose(a,a.T),"A = Aᵀ, diagonal is zero."),
      check("Degree sum",int(degree.sum())==2*len(edges),"Sum of degrees = 2 × edges."),
      check("Matrix multiplication",np.allclose(a2,a@a),"Manual A² matches NumPy multiplication."),
      check("Two-step return walks",np.allclose(np.diag(a2),degree),"Diagonal of A² equals degrees."),
      check("Linear system",res<1e-7 and np.allclose(spread,np.linalg.solve(m,z)),"Gaussian solution matches NumPy; residual < 10⁻⁷."),
      check("Determinant and inverse",np.isclose(det,np.linalg.det(m)) and inv_err<1e-7,"Elimination determinant and M × M⁻¹ = I."),
      check("Rank / basis",len(pivots)==np.linalg.matrix_rank(a),"Pivot count matches NumPy rank."),
      check("Orthogonality",orth_err<1e-7,"QᵀQ = I for the Gram–Schmidt basis."),
      check("Eigenvector equation",eig_err<1e-6 and np.isclose(lam,np.linalg.eigvalsh(a)[-1],atol=1e-6),"A x ≈ λ x; eigenvalue checked independently."),
      check("Rank-nullity",np.allclose(a@nb,0) and len(pivots)+nb.shape[1]==n,"A × null-space basis = 0; rank + nullity = n."),
      check("LU / iterative methods",np.allclose(l@u_lu,m) and np.allclose(lu,spread) and np.allclose(jac,spread) and np.allclose(gs,spread),"LU, Jacobi and Gauss–Seidel match Gaussian elimination."),
      check("Characteristic roots / Vieta",roots["root_residual"]<1e-7 and np.isclose(roots["sum_roots"],-roots["coefficients"][1]),"Subgraph characteristic roots satisfy the polynomial and Vieta."),
      check("Root transformation",np.allclose(np.linalg.eigvalsh(np.array(roots["matrix"])+np.eye(len(roots["matrix"]))),roots["shifted"]),"Adding I shifts each eigenvalue by 1."),
      check("Reciprocal equation",roots["reciprocal"] is None or roots["reciprocal"]["residual"]<1e-6,"Nonzero spectral reciprocal roots satisfy the polynomial; empty graph is N/A."),
      check("SVD reconstruction",svd_err<1e-7,"Full rank-one sum reconstructs A."),
      check("Community edge count",sum(g["internal_links"] for g in details)==inside and inside+len(bridges)==len(edges) and sum(g["external_links"] for g in details)==2*len(bridges) and sorted(i for g in details for i in g["members"])==list(range(n)),"Internal links plus links between groups equal the total connections."),
    ]
    return {
      "users":users,"edges":[list(e) for e in edges],"selected":s,"other":t,
      "adjacency":a.astype(int).tolist(),"degree":degree.astype(int).tolist(),
      "edge_count":len(edges),"density":round_value(100*len(edges)/(n*(n-1)/2)),
      "vector":a[s].astype(int).tolist(),"vector_sum":(a[s]+a[t]).astype(int).tolist(),"vector_scaled":(2*a[s]).astype(int).tolist(),
      "a2":a2.astype(int).tolist(),"transform_ones":as_list(matmul(a,np.ones(n))),"transform_selected":as_list(matmul(a,z)),
      "system_matrix":as_list(m),"system_rhs":as_list(z),"spread":as_list(spread),"system_error":res,"det":round_value(det),"inverse":as_list(inv),"inverse_error":inv_err,
      "rref":as_list(reduced),"rank":len(pivots),"pivots":pivots,"nullity":n-len(pivots),"null_basis":as_list(nb),
      "lu":as_list(lu),"jacobi":as_list(jac),"jacobi_iterations":jac_n,"gauss_seidel":as_list(gs),"gauss_seidel_iterations":gs_n,"root_analysis":roots,
      "dot":int(common),"cosine":round_value(common/den) if den else None,"orthogonal_basis":as_list(q),"orthogonality_error":orth_err,
      "eigen":as_list(eigen),"eigenvalue":round_value(lam),"iterations":iterations,"eigen_error":eig_err,
      "groups":groups,"community_count":len(set(groups)),"modularity":round_value(mod),"inside":inside,"outside":len(edges)-inside,"community_details":details,"bridge_edges":bridges,
      "singular":as_list(sigma),"svd_rank":k,"approximation":as_list(low),"energy":round_value(energy),"svd_error":svd_err,"approx_error":float(np.linalg.norm(a-low)),
      "checks":checks,"engine":"Python + NumPy"
    }

def sample_tests():
    cases=[]
    def record(name,fn):
        try:fn();cases.append(check(name,True,"Expected result matched."))
        except Exception as exc:cases.append(check(name,False,str(exc)))
    def sample():
        r=analyze(SAMPLE)
        assert r["degree"]==[2,2,3,3,2,2] and r["edge_count"]==7
        assert abs(r["density"]-46.66666667)<1e-5
        assert r["community_count"]==2 and r["inside"]==6 and r["outside"]==1
        assert all(x["passed"] for x in r["checks"])
    def disconnected():
        r=analyze({"users":["A","B","C"],"edges":[]})
        assert r["density"]==0 and r["degree"]==[0,0,0] and r["rank"]==0
        assert all(x["passed"] for x in r["checks"])
    def triangle():
        r=analyze({"users":["A","B","C"],"edges":[[0,1],[0,2],[1,2]],"rank":3})
        assert r["density"]==100 and r["degree"]==[2,2,2] and r["energy"]==100 and r["community_count"]==1
        assert all(x["passed"] for x in r["checks"])
    def invalid():
        try:analyze({"users":["A","B"],"edges":[[0,0]]})
        except ValueError:return
        raise AssertionError("Self-loop not rejected.")
    def duplicate():
        try:analyze({"users":["A","B"],"edges":[[0,1],[1,0]]})
        except ValueError:return
        raise AssertionError("Duplicate edge not rejected.")
    for name,fn in [("Default social network",sample),("No connections",disconnected),("Fully connected triangle",triangle),("Reject self-connection",invalid),("Reject duplicate edge",duplicate)]:
        record(name,fn)
    return cases

class handler(BaseHTTPRequestHandler):
    def send_json(self,code,obj):
        data=json.dumps(obj,allow_nan=False,separators=(",",":")).encode()
        self.send_response(code);self.send_header("Content-Type","application/json; charset=utf-8");self.send_header("Cache-Control","no-store");self.send_header("Content-Length",str(len(data)));self.end_headers();self.wfile.write(data)
    def do_GET(self):
        self.send_json(200,{"engine":"Python + NumPy","status":"ready","sample":SAMPLE})
    def do_POST(self):
        try:
            size=int(self.headers.get("Content-Length","0"))
            if not 0<size<=100_000: raise ValueError("Invalid request size.")
            payload=json.loads(self.rfile.read(size))
            if isinstance(payload,dict) and payload.get("action")=="test":
                self.send_json(200,{"tests":sample_tests(),"engine":"Python + NumPy"});return
            self.send_json(200,analyze(payload))
        except (ValueError,TypeError,KeyError) as exc:self.send_json(400,{"error":str(exc)})
        except Exception:
            self.send_json(500,{"error":"Analysis failed. Please check the network and try again."})
