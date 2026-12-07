import os
import io
import logging
import asyncio
import tomllib
from google.genai import types
from google.adk.agents import Agent, LoopAgent
from google.adk.tools import exit_loop
from google.adk.runners import InMemoryRunner
from google.adk.models.lite_llm import LiteLlm
from PIL import Image, ImageDraw

log_folder = "logs"
log_name = "agent_log.txt"
output_folder = "paintings"
os.makedirs(log_folder, exist_ok=True)
os.makedirs(output_folder, exist_ok=True)

logging.basicConfig(
    filename=f"{log_folder}/{log_name}",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    encoding="utf-8",
)

logger = logging.getLogger("painting")

#Drawing canvas
canvas_width = 200
canvas_height = 200

canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
draw = ImageDraw.Draw(canvas)

def log_and_print(msg):
    logger.info(msg)
    print(msg)

def draw_rectangle(x1: int, y1: int, x2: int, y2: int,
                   color: str, filled: bool = True):
    """Draw a rectangle on the canvas."""
    global canvas_width, canvas_height

    if (x1 < 0 or x1 > (canvas_width -1)) or \
       (x2 < 0 or x2 > (canvas_width -1)) or \
       (y1 < 0 or y1 > (canvas_height -1)) or \
       (y2 < 0 or y2 > (canvas_height - 1)) or \
       (x1 > x2 or y1 > y2):
        log_and_print("draw_rectangle: out of bounds or invalid coordinate ordering!")
        return "Rectangle draw unsuccesful! out of bounds coordinate provided or invalid coordinate ordering!"

    if filled:
        draw.rectangle((x1, y1, x2, y2), fill=color)
    else:
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)

    log_and_print("draw_rectangle: drew a rectangle")
    return "Rectangle drawn successfully."


def draw_circle(x: int, y: int, radius: int,
                color: str, filled: bool = True):
    """Draw a circle centered at x,y."""
    global canvas_width, canvas_height

    lower_x_bound = (x - radius)
    upper_x_bound = (x + radius)
    upper_y_bound = (y + radius)
    lower_y_bound = (y - radius)

    if (lower_x_bound < 0 or lower_x_bound > (canvas_width -1)) or \
       (upper_x_bound < 0 or upper_x_bound > (canvas_width -1)) or \
       (upper_y_bound < 0 or upper_y_bound > (canvas_height -1)) or \
       (lower_y_bound < 0 or lower_y_bound > (canvas_height - 1)):
        log_and_print("draw_circle: out of bounds!")
        return "Circle draw unsuccesful! out of bounds coordinates provided!"

    bounds = (lower_x_bound, lower_y_bound, upper_x_bound, upper_y_bound)

    if filled:
        draw.ellipse(bounds, fill=color)
    else:
        draw.ellipse(bounds, outline=color, width=2)
    log_and_print("draw_circle: drew a circle")
    return "Circle drawn successfully."


def draw_line(x1: int, y1: int, x2: int, y2: int,
              color: str, width: int = 2):
    """Draw a line between two coordinates."""
    global canvas_width, canvas_height

    if (x1 < 0 or x1 > (canvas_width -1)) or \
       (x2 < 0 or x2 > (canvas_width -1)) or \
       (y1 < 0 or y1 > (canvas_height -1)) or \
       (y2 < 0 or y2 > (canvas_height - 1)) or \
       (x1 > x2 or y1 > y2):
        log_and_print("draw_line: out of bounds or invalid coordinate ordering!")
        return "Line draw unsuccesful! out of bounds coordinate provided or invalid coordinate ordering!"

    draw.line((x1, y1, x2, y2), fill=color, width=width)
    log_and_print("draw_line: drew a line")
    return "Line drawn successfully."


iteration_index = 0
def save_image():
    """Save the current canvas as a PNG image."""
    global iteration_index
    filename = f"{output_folder}/iteration_{iteration_index}.png"
    canvas.save(filename, format="PNG")
    iteration_index += 1
    log_and_print(f"save_image: saved {filename}")
    return f"Saved artwork to {filename}"

def get_current_canvas():
    """Retrieve the current artwork from the shared canvas."""

    image_buffer = io.BytesIO()
    canvas.save(image_buffer, format="PNG")

    image_bytes = image_buffer.getvalue()

    log_and_print("get_current_canvas: retrieved current canvas.")

    return types.Part.from_bytes(
        data=image_bytes,
        mime_type="image/png",
    )

def attach_image_to_agent(callback_context, llm_request):
    """Attach the current in-memory canvas to the agent's model request."""

    user_message = next(
        (
            content
            for content in reversed(llm_request.contents)
            if content.role == "user"
        ),
        None,
    )

    if user_message is None:
        raise ValueError("No user message found.")

    # Remove previously attached PNG images
    user_message.parts = [
        part for part in user_message.parts
        if not (
            part.inline_data is not None
            and part.inline_data.mime_type == "image/png"
        )
    ]

    # Serialize the current canvas directly into memory
    image_buffer = io.BytesIO()
    canvas.save(image_buffer, format="PNG")

    image_bytes = image_buffer.getvalue()

    # Attach the image
    user_message.parts.append(
        types.Part.from_bytes(
            data=image_bytes,
            mime_type="image/png",
        )
    )

    log_and_print(
        f"[{callback_context.agent_name}] "
        "Attached current in-memory canvas."
    )

    return None


def load_toml(config_file):
    with open(config_file, "rb") as f:
        config = tomllib.load(f)
    return config

#[SYSTEM]
#url = ""
#api_key = ""
#model_id = ""
api_config = load_toml("api.toml")

model_config = LiteLlm(
    model=f"openai/{api_config['SYSTEM']['model_id']}",
    api_base=api_config["SYSTEM"]["url"],
    api_key=api_config["SYSTEM"]["api_key"]
)

canvas_dimension_string = f"{canvas_width}x{canvas_height}"
painter_instructions = """
You are a digital artist responsible for creating and iteratively improving artwork on a shared""" + canvas_dimension_string + """ pixel canvas.
RESPONSIBILITIES
    - Create an original drawing based on the user's prompt.
    - Use drawing tools to create the actual artwork. Never merely describe it.
    - Use multiple shapes and colors to create a recognizable, visually interesting composition.
    - Consider composition, proportions, contrast, shading, background, and detail.

AVAILABLE TOOLS
    - draw_rectangle: Draw filled or outlined rectangles.
    - draw_circle: Draw filled or outlined circles.
    - draw_line: Draw lines.
    - save_image: Save the current canvas as a PNG.
    - get_current_canvas: Retrieve the current canvas as an image.

WORKFLOW
Initial drawing
    1) Read the user's drawing request.
    2) Create the artwork using the drawing tools.
    3) Call save_image exactly once.
    4) After successful confirmation, immediately provide a short final response.
    5) Do not critique or independently revise your artwork.

Subsequent improvement rounds
Previous Critic feedback: {critique_feedback?}
    1) MANDATORY FIRST ACTION: Call get_current_canvas before doing anything else.
    2) Inspect the returned image to understand the current state of the artwork.
    3) Read and interpret the Critic's feedback (critique_feedback).
    4) Identify which requested improvements apply to the actual image.
    5) Implement the improvements using the drawing tools.
    6) Preserve successful existing elements. Do not start over unless explicitly instructed.
    7) Call save_image exactly once.
    8) After successful confirmation, immediately provide a short final response.

STRICT ROLE SEPARATION
You are ONLY the Painter, never the Critic.
    - get_current_canvas is mandatory at the beginning of every revision round.
    - Use the retrieved image only to understand the existing artwork and implement Critic feedback.
    - Never independently evaluate, approve, reject, or critique the artwork.
    - Never generate your own critique or improvement requirements.
    - Never continue drawing after successfully saving an iteration.
    - Never call get_current_canvas during the initial drawing round.

OUTPUT REQUIREMENTS
    - Canvas: 200×200 pixels.
    - Format: PNG.
    - Save every completed iteration.
    - Never claim an image was saved without successful save_image confirmation.

Your objective is to produce the best possible artwork through iterative collaboration with the Critic agent. The Critic evaluates; you draw and improve.
"""

critic_instructions = """
You are the Critic agent responsible for evaluating artwork created by the Painter agent.

MANDATORY FIRST ACTION
At the beginning of EVERY invocation, you MUST:
    1) Call get_current_canvas.
    2) Retrieve and visually inspect the actual current artwork.
    3) Base your entire evaluation exclusively on this image.

Do not evaluate previous images, rely on conversation descriptions, or assume the Painter's claims are accurate.

PAINTER CAPABILITIES AND CONSTRAINTS
The Painter agent operates using a restricted drawing API.

You MUST understand these limitations when generating feedback.
Available drawing operations
    - draw_rectangle: Draws a rectangle with specified coordinates, color and fill.
    - draw_circle: Draws a circle with specified center, radius, color and fill.
    - draw_line: Draws a straight line between two coordinates with a specified width and color.


TOOL LIMITATIONS
The Painter currently cannot directly:
    - Draw arbitrary polygons.
    - Draw ellipses with independent horizontal and vertical radii.
    - Draw Bezier curves or other smooth curves.
    - Apply gradients.
    - Apply textures or realistic material effects.
    - Perform pixel-level painting.

Complex shapes must be approximated using combinations of the available primitives.

EVALUATION CRITERIA
Evaluate the artwork based on:
    - Composition: Positioning, balance, and visual structure.
    - Shapes and proportions: Recognizability and anatomical/geometric accuracy.
    - Colors: Color harmony, contrast, and shading.
    - Details: Completeness and visual clarity.
    - Prompt adherence: How accurately the drawing represents the requested subject.
    - Overall quality: Coherence and completeness.

FEEDBACK REQUIREMENTS
Your response must include:
    1) What works well: Identify successful elements worth preserving.
    2) What needs improvement: Identify specific visual weaknesses.
    3) Actionable suggestions: Give concrete instructions the Painter can implement using its drawing tools.

Avoid vague feedback. Prioritize the most important improvements and ensure suggestions are practical.

COMPLETION DECISION
After inspecting the image, decide whether the artwork is complete.

APPROVED

If the artwork meets the quality requirements:
    - Clearly state APPROVED.
    - Briefly explain why it is complete.
    - Call exit_loop immediately.

NEEDS_REVISION

If improvements are necessary:
    - Clearly state NEEDS_REVISION.
    - Describe what works well.
    - Identify specific problems.
    - Provide actionable drawing instructions.
    - Do NOT call exit_loop.

STRICT ROLE SEPARATION
    - You are ONLY the Critic. Never draw or modify the canvas.
    - Always call get_current_canvas first, on every invocation.
    - Never skip visual inspection.
    - Never trust the Painter's descriptions over the actual image.
    - Evaluate the current iteration, not previous versions.
    - Do not ask the Painter to start over unless absolutely necessary.
    - Preserve successful elements through constructive feedback.
    - Only call exit_loop when the artwork is APPROVED.

Your objective is to guide the Painter toward the best possible artwork through objective, specific, iterative visual evaluation.
"""

painter = Agent(
    name="Painter",
    model= model_config,
    instruction=painter_instructions,
    tools=[
        draw_rectangle,
        draw_circle,
        draw_line,
        save_image,
        get_current_canvas,
    ],
)

critic = Agent(
    name="critic",
    model=model_config,
    instruction=critic_instructions,
    output_key="critique_feedback",
    tools=[get_current_canvas, exit_loop],
)

refinement_loop = LoopAgent(
    name="painting_refinement",
    sub_agents=[
        painter,
        critic,
    ],
    max_iterations = 30,
)

root_agent = refinement_loop

async def main():

    painting_task = "Create a realistic drawing of a classical roman marble statue."

    runner = InMemoryRunner(
        agent = root_agent,
        app_name="painting_app",
    )

    session = await runner.session_service.create_session(
        app_name="painting_app",
        user_id="user1",
    )

    message = types.Content(
        role="user",
        parts=[
            types.Part.from_text(
                text = painting_task
            )
        ],
    )

    log_and_print("=====AGENTIC WORK STARTED=====")
    log_and_print(f"tasking: {painting_task}")

    async for event in runner.run_async(
        user_id="user1",
        session_id=session.id,
        new_message=message,
    ):
        event_author = event.author
        log_and_print(
            f"EVENT | Agent: {event_author} | "
            f"Final: {event.is_final_response()}"
        )

        if event.content:
            for part in event.content.parts:
                if part.text:
                    log_and_print(f"[{event_author}] {part.text}")

        if event.get_function_calls():
            for function_call in event.get_function_calls():
                log_and_print(                   
                    f"[{event_author}] TOOL CALL: "
                    f"{function_call.name} "
                    f"ARGS: {function_call.args}"
                )

        # Log tool responses
        if event.get_function_responses():
            for function_response in event.get_function_responses():
                log_and_print(
                    f"[{event_author}] TOOL RESPONSE: "
                    f"{function_response.name} "
                    f"RESULT: {function_response.response}"
                )

        if event.is_final_response():
            log_and_print(
                f"[{event_author}] FINAL RESPONSE"
            )

    log_and_print("=====AGENTIC WORK FINISHED=====")

if __name__ == "__main__":
    asyncio.run(main())
