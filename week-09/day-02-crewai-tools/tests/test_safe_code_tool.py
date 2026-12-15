from tools.safe_code_tool import SafePythonExecutionTool

def test_arithmetic():
    assert "Result: 24.0" in SafePythonExecutionTool()._run("(1250-950)/1250*100")

def test_math_function():
    assert "Result: 9.0" in SafePythonExecutionTool()._run("round(sqrt(81), 2)")

def test_import_rejected():
    assert "Rejected" in SafePythonExecutionTool()._run("__import__('os').getcwd()")

def test_file_access_rejected():
    assert "Rejected" in SafePythonExecutionTool()._run("open('secret.txt').read()")

def test_assignment_rejected():
    assert "Rejected" in SafePythonExecutionTool()._run("x = 5")
