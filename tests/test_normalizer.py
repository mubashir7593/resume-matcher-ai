
import pytest

from matcher.taxonomy.normalizer import extract_skills


def test_basic_python_extraction():
    result = extract_skills("I have experience with Python.")
    assert result["canonical_skills"] == ["python"]


def test_python_alias():
    result = extract_skills("I use Python3 and py.")
    assert result["canonical_skills"] == ["python"]


def test_nodejs_variations():
    result = extract_skills("Node.js, nodejs and node js")
    assert result["canonical_skills"] == ["nodejs"]


def test_scikit_learn_aliases():
    result = extract_skills("I use sklearn and scikit learn.")
    assert result["canonical_skills"] == ["scikit-learn"]


def test_cpp_detection():
    result = extract_skills("C++ is one of my skills.")
    assert result["canonical_skills"] == ["cpp"]


def test_csharp_detection():
    result = extract_skills("I develop applications using C#.")
    assert result["canonical_skills"] == ["csharp"]


def test_go_does_not_match_google():
    result = extract_skills("I use Google Sheets every day.")
    assert "go" not in result["canonical_skills"]


def test_go_matches_standalone():
    result = extract_skills("I have experience with Go.")
    assert "go" in result["canonical_skills"]


def test_r_does_not_match_react():
    result = extract_skills("I build applications using React.")
    assert "r" not in result["canonical_skills"]


def test_r_matches_standalone():
    result = extract_skills("I use R for statistical analysis.")
    assert "r" in result["canonical_skills"]


def test_case_insensitive_matching():
    result = extract_skills("PYTHON, PyTorch and TENSORFLOW")
    assert result["canonical_skills"] == [
        "python",
        "pytorch",
        "tensorflow",
    ]


def test_duplicate_skills_are_unique():
    result = extract_skills("Python Python3 PYTHON py")
    assert result["canonical_skills"] == ["python"]


def test_empty_text():
    result = extract_skills("")
    assert result == {
        "canonical_skills": [],
        "matched_aliases": {},
    }


def test_no_skills_found():
    result = extract_skills("I enjoy reading books and travelling.")
    assert result["canonical_skills"] == []


def test_multiple_categories():
    result = extract_skills(
        "Python, React, PostgreSQL, Docker and AWS"
    )
    assert result["canonical_skills"] == [
        "aws",
        "docker",
        "postgresql",
        "python",
        "react",
    ]


def test_aliases_are_returned():
    result = extract_skills("I use Python3 and sklearn.")
    assert "Python3" in result["matched_aliases"]["python"]
    assert "sklearn" in result["matched_aliases"]["scikit-learn"]


def test_google_does_not_match_go():
    result = extract_skills("Google Cloud Platform")
    assert "go" not in result["canonical_skills"]


def test_reactjs_does_not_match_r():
    result = extract_skills("ReactJS development")
    assert "r" not in result["canonical_skills"]


def test_skill_inside_punctuation():
    result = extract_skills("(Python), [Docker], and {FastAPI}")
    assert result["canonical_skills"] == [
        "docker",
        "fastapi",
        "python",
    ]


def test_non_string_input():
    with pytest.raises(TypeError):
        extract_skills(None)


def test_dotnet_detection():
    result = extract_skills("I develop applications using .NET.")
    assert "dotnet" in result["canonical_skills"]


def test_dotnet_does_not_match_inside_aspnet():
    result = extract_skills("I have experience with ASP.NET.")
    assert "dotnet" not in result["canonical_skills"]
