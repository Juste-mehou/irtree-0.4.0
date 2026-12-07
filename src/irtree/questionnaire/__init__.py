"""
The questionnaire (``docs/questionnaire.md``) as code: the shared core of every
specification interface.

``Form`` holds the answers and derives everything else: which questions are
asked now, their options and defaults, the checks, and the compiled program
(``IRTree`` model object code).  ``wizard`` is interface A, the text prompts.
Other interfaces (notebook form, web page, AI interviewer) drive the same
``Form``.
"""
from irtree.questionnaire.form import Form, normalize
from irtree.questionnaire.parse import parse_text, show_value
from irtree.questionnaire.questions import BY_ID, QUESTIONS
from irtree.questionnaire.schema import REQUIRED, AnswerError, Instance, Option, Problem, Question
from irtree.questionnaire.text_ui import WizardResult, wizard

__all__ = [
    "Form", "wizard", "WizardResult", "QUESTIONS", "BY_ID", "Question", "Instance", "Option",
    "Problem", "AnswerError", "REQUIRED", "parse_text", "show_value", "normalize",
]
