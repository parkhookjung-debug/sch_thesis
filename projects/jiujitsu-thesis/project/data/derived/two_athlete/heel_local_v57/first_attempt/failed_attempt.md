# First v57 inference attempt

Inference stopped before model loading, feature inference, or optimizer updates.
Importing `verify` from `heel_data_ablation_v40` transitively imported
`scipy.optimize` through the CPU evaluation modules. The isolated GPU runtime
does not contain SciPy. Error: `ModuleNotFoundError: No module named 'scipy'`.

The original sealed method plan, comparison protocol, and encoder code are
retained here. No features were generated. A separate `heel_local_views_v57_compat`
output uses the same crop and model method with a lightweight hash-only verifier.
No package installation or change to prior models, references, or runtimes is needed.
