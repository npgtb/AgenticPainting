# RUNNING
1) Install requirements
```pip install -r requirements.txt```

2) provide a toml config named 'api.toml' using the following structure:
```
[SYSTEM]
url = "GENERATION_API_ENDPOINT"
api_key = "API_KEY"
model_id = "GENERATION_MODEL_IDENTIFIER"
```

3) run ```python painter.py```

# PAINTER TASK
The agents are tasked with creating a painting of a realistic roman marble statue by the task prompt:
```Create a realistic drawing of a classical roman marble statue.``` 
It is a good tasking because it prevents the critic from accepting a simple stick figure drawing.
Painter has to continiously improve on its drawing iteration by iteration.

# CODE STRUCTURE
```painter.py``` implements two LiteLlm based adk agents. One is tasked with painting the picture and other is tasked with critiquing and deciding when
the painting is complete. ```PILLOW``` package is used to create a 200x200 canvas for the activity. The painter agent interacts with this canvas using four
tool function calls:
- ```draw_rectangle```. Allows the drawing agent to draw a filled/unfilled colourful rectangle on the canvas.
- ```draw_circle```. Allows the drawing agent to draw a filled/unfilled colourful circle on the canvas.  
- ```draw_line```. Allows the drawing agent to draw a colourful line on the canvas. 
- ```save_image```. The painter agent is instructed to save the canvas as the final step of the iteration.

```PILLOW``` package image object allows easy saving and attachment to the agent messages. it also provides convinient set of 
drawing functions for modifying the canvas. Rectangle, Circle and line are a solid set of basic shapes for drawing.

Both the painter and critique agents are provided with the current canvas as it stands. This is done via another tool ```get_current_canvas```. 
Strict instructions are provided for both agents when it has to call and fetch the canvas. A tool approach was chosen, because attaching the 
image to the message history over and over again was confusing the agents. A tool call creates a natural logic path for the agent to handle the
data.

A ```LoopAgent``` over sees the execution of the interaction between the 
painter agent and the critic agent. It is limited to maximum of thirty loops. All interaction is logged into file and the console.

# OUTPUT
## Paintings
Iteration results are saved into the path ```./paintings```

## Log
Interaction between the agents and tool usage is saved into the log that is output to ```./logs/agent_log.txt``` 


# OUTPUT OBSERVATIONS
One mistake that was made initially was not providing the critic with the information about the constrained tool set of the painter.
This led to unhelpful communications between the agents and to deteriorating painting results. After fixing this critics feedback
became more friendly to the painter and it did not strugle with translating them into actions. Critic was also able to understand the 
limitations of the tool set and even tho the prompt was very demanding, it reasoned that the peak had been archieved with limited tool set.
