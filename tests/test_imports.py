def test_imports():
    import sagemaker_notebook_utils as snu
    assert snu.AthenaClient is not None