"""Prompt template rendering must be single-pass.

A variable value that happens to contain placeholder-shaped text (user
input, retrieved documents, code samples) must be inserted literally, not
expanded as if it were part of the template. Rendering must not depend on
the order variables are passed in.
"""

import pytest

from neatlogs.prompt.template import SystemPromptTemplate, UserPromptTemplate

TEMPLATE_CLASSES = [SystemPromptTemplate, UserPromptTemplate]


@pytest.mark.parametrize("template_class", TEMPLATE_CLASSES)
def test_value_containing_placeholder_is_not_resubstituted(template_class):
    template = template_class("{{a}} {{b}}")

    forward = template.compile(a="{{b}}", b="INJECTED")
    reverse = template.compile(b="INJECTED", a="{{b}}")

    assert forward == "{{b}} INJECTED"
    assert reverse == "{{b}} INJECTED"


@pytest.mark.parametrize("template_class", TEMPLATE_CLASSES)
def test_message_list_value_containing_placeholder_is_not_resubstituted(template_class):
    template = template_class([{"role": "user", "content": "{{a}} {{b}}"}])

    rendered = template.compile(a="{{b}}", b="INJECTED")

    assert rendered == [{"role": "user", "content": "{{b}} INJECTED"}]


@pytest.mark.parametrize("template_class", TEMPLATE_CLASSES)
def test_normal_multi_variable_render_still_substitutes_all(template_class):
    template = template_class("You are a {{role}} assistant for {{topic}}.")

    rendered = template.compile(role="helpful", topic="billing")

    assert rendered == "You are a helpful assistant for billing."
