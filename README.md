# Network Lab — Social Network Analysis and Community Detection

LG-10 Linear Algebra Engineering project. The app analyses an undirected, unweighted network of 2–50 users. All demo data is fictional.

## Team
- Alluri Bhargav Shankar — 252U1R1011
- Chevala Venkateswararao — 252U1R1058
- B.Varshini — 252U1R1026
- B.Lokesh — 252U1R1047
- B.Venu Gopal — 252U1R1019

## Run and test
Use Python 3.12+ and install NumPy: `python -m pip install -r requirements.txt`.
Run `python -m unittest discover -s tests -v` and `node tests/test_dashboard.cjs`.
Vercel serves `index.html` and the Python function at `/api/analyze`. For a local site, use `python local_server.py` and open http://localhost:8000.

## Website options

- **Network**: add or remove users and connections, inspect a user, and see the network graph.
- **Communities**: compare communities by member count, internal connections, or density. Highlight one community, inspect members, and see links between communities. Ties are shown for largest and most-connected groups.
- **Top users**: compare users by direct connections (degree) and influence (eigenvector centrality). Equal scores share a rank.
- **10 Modules** and **Verification & tests**: demonstrate the original syllabus and check Python calculations.

Community membership, internal links, external links, and density come from the Python API. The browser sorts and displays those results.

## Ten syllabus modules
1. Fields, scalars and connection vectors: real-valued NumPy arrays, addition, scaling.
2. Vector spaces: Gauss–Jordan pivots, span, basis, dimension, Gram–Schmidt.
3. Matrices: adjacency, manual A², determinant and inverse via elimination.
4. Linear transformations: A times a vector, range, null-space basis, rank-nullity.
5. Systems: Mx=e with M=I−0.5A/(n−1), Gaussian, LU, Jacobi and Gauss–Seidel.
6. Eigenvalues/vectors: shifted power iteration for influence, independent eigenvalue check.
7. Roots: characteristic polynomial of a small induced subgraph and Vieta.
8. Formation/transformation: shift, negate and scale eigenvalue roots; form polynomials manually.
9. Reciprocal equations: derived spectral pair λ and 1/λ, quadratic formula, residual. Not a grouping algorithm.
10. SVD: NumPy decomposition, explicit rank-one sums, low-rank matrix and energy.

## Verification
The sample graph has six users, seven edges and two groups. Manual degree sum and density, independent NumPy checks, root verification and SVD reconstruction are included; unit and API test routes exercise valid/invalid cases. The UI shows errors rather than substituting browser-only calculations. No database or private student data is required.
