# Upstream issues found while porting (MF-LBM-CUDA ad6073c)

Not port defects: they stand on CUDA too. Reported here, not fixed by the port.

1. **Malformed VTK in single precision with double field output.**
   `IO_multiphase.cpp` (vtk_type 1) labels every SCALARS block by
   `output_fieldData_precision_cmd` ("double" for 1) but writes each value with
   `sizeof(T_P)`. A SINGLE_PRECISION build with the flag at 1 therefore writes
   4-byte values under a "double" label. The project's harness sets the flag to
   match the build (0 for sp, 1 for dp; `adapters/mf_case.py`).
2. **The final full flow field is written twice** (`full_flow_field_<ntime_max>`
   and `_<ntime_max+1>`, identical), and the run reports "ended after 1001
   iterations" for `max_time_step 1000`: the loop runs ntime_max+1 iterations of
   the main kernel pair (501 odd + 500 even dispatches). Harmless for the port;
   the reference is the same code, so both count the same steps.
3. **Geometry names must end in a digit** (README): the reader strips trailing
   non-digits from the path, and a name without one (the shipped `tube_sphere`)
   makes it spin. The harness copies such a geometry under
   `<name>_<nx>_<ny>_<nz>.dat`.
4. **`input/job_status.txt` is compared whole**: a trailing newline makes the
   run stop with "Wrong simlation status".
