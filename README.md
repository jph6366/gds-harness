# gds-harness
Harnessing small language model agents to execute geospatial data science workflows from geostatistical analysis to geospatial visualization, and other data science tasks



## Interface

llama.cpp python bindings

## Agent Design

### Reading


#### [Effective context engineering for AI agents](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)

#### [Executable Code Actions Elicit Better LLM Agents](https://arxiv.org/abs/2402.01030)

#### [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366) 

#### [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)


#### [GISclaw: An Open-Source LLM-Powered Agent System for Full-Stack Geospatial Analysis](https://www.researchgate.net/profile/Han_Jinzhen/publication/403306746_GISclaw_An_Open-Source_LLM-Powered_Agent_System_for_Full-Stack_Geospatial_Analysis/links/69cf8480ac38122875660605/GISclaw-An-Open-Source-LLM-Powered-Agent-System-for-Full-Stack-Geospatial-Analysis.pdf)

<img width="1487" height="655" alt="image" src="https://github.com/user-attachments/assets/45451824-420a-4ae2-93b7-7495e55044e6" />
> GISClaw, an open-source agent system that integrates an LLM reasoning core with a persistent Python sandbox, a comprehensive suite of open-source GIS libraries, and a web-based interactive interface for full-stack geospatial analysis spanning vector, raster, and tabular data.


<img width="790" height="553" alt="image" src="https://github.com/user-attachments/assets/8c541cd5-4109-4ac5-8a3d-5c1a1fc53b9e" />
> GISClaw implements two pluggable agent architectures--a Single Agent ReAct loop and a Dual Agent Plan-Execute-Replan pipeline--and supports six heterogenous LLM backends...


> Through three key engineering innovations--Schema Analysis bridging the task-data information gap, Domain Knowledge injection for domain-specific workflows, and an Error Memory mechanism for intelligent self-correction--GISClaw achieves up to 96% task success on *GEOANALYSTBENCH*

1. **Schema Analysis** addresses a fundamental information gap between task descriptions and actual data schemas
  - GIS datasets frequently use abbreviated or domain-specific column names that LMs cannot infer from task descriptions
  - agent's first action is to inspect data and metadata before generating any analytical code

2. **Package Constraint** prevent an agent from generating code from non-existing and uncurated dependencies
3. **High-level workflow & domain-knowledge injection** supplies task-specific procedural knowledge beyond an LLM's parametric capabilties
   - *what analysis to perform*
   - *how to code it*
   - GISClaw accepts a user-provided high-level workflow or domain knowledge as an optional input field
     - and injects it directly into the agent prompt

#### [OpenEarth-Agent: From Tool Calling to Tool Creation for Open-Environment Earth Observation](https://arxiv.org/html/2603.22148v1)

> Rather than calling pre-defined tools, OpenEarth-Agent employs adaptive workflow planning and tool creation to generate specialized tools tailored to unseen data and tasks. This adaptability is bolstered by an open-ended integration of multi-stage tools and cross-domain knowledge bases, enabling robust execution in the entire EO pipeline across multiple application domains

*closed nature of tool calling limits data and task generalization*

*restricted operational scopes limit end-to-end cross-domain generalization*

1. **Adaptive workflow planning and tool creation**
   - real-time data exploration and task logic planning to structure data and contextualize tasks
   - upon tool creation and task execution
     - it leverages domain-specific geoscience knowledge for result verification
       - and iteratively optimizes the synthesized tools
   - confronted with diverse data and tasks
     - agent synthesizes code-probing tools
       - to perceive metadata and spatio-temporal-modal characteristics of multi-source data in real-time
   - conditioned on data insights and task context
     - agent structures the task execution into a DAG
       
2. **Open-ended tool and knowledge integration**
   - incorporates tool and knowledge integration
     - agent leverages these resources to enable dynamic planning and real-time tool synthesis
       - adapting to heterogenous data and complex tasks
   - integrates specialized functions and templates
     - for multi-source data acquisition and preprocessing
     - for multi-paradigm feature extraction
     - for multi-dimensional geospatial analysis
    
  <img width="3468" height="2231" alt="image" src="https://github.com/user-attachments/assets/84d06ebe-9ef3-4799-975a-e08b8e872940" />

## Model Integration

### Qwen

Qwen3.6 35B A3B

### Gemma

Gemma 4 26B A4B

### GLM

GLM-4.7-Flash

### Llama

Llama-3.2-3B-Instruct

### DeepSeek

DeepSeekMoE 16B
DeepSeek-V2-Lite

### Nvidia

NVIDIA-Nemotron 3.5 Lightning 30B A3B



## Harness Design

### Reading


#### [Rethinking the Evaluation of Harness Evolution for Agents](https://arxiv.org/pdf/2607.12227)
    - The goal is to make explicit whether performance gains reflect reusable harness improvement
    - or test-time discovery over the evaluated tasks
      
    - Given a fixed agent policy, a task distribution, and a compute budget,
      - each method is specified by what it updates and what feedback it observes
    - We consider four methods: 
    
1. **parallel sampling**
       - generates multiple trajectories in parallel from the policy using a fixed harness
         - K trajectories expand the action space to improve likelihood of a correct trajectory
           - relies on model self-selection to choose best candidate among sampled solutions
           - or with (unit test cases) verifiable signals that are used to select the final response
2. **sequential refinement**
       - allocates the budget to depth
         - each interaction that extends the task horizon
           - builds on the last trajectory
       - the model leverages prior reasoning
         - and explores alternative solution paths to guide refinement in subsequent turns
         
       - sample the first trajetory based on the prompt
         - we condition the next trajectory on the previous one
         - letting the agent reflect on and revise its prior attempt
           - using the same fixed harness


3. **harness evolution**
   - retains the iterative loop of sequential refinement 
     - but allocate budget to the harness surrounding the policy
       - rather than to tracjectories alone
     - and optimize across a task distribution rather than fitting to one task
     
 - a batch of tasks is drawn and experience initialized with them is tored
   - sampling _m_ rollouts per task under current harness
     - each round contributes a piece of evidence
 - a meta agent drives the search
   - reads an observation of accumulated store and emits the next harness
     - starting from a seed harness
       - search optimizes the harness toward success on the task distribution, or on a held-out set
   
 - we select the harness in the store with the highest aggrregate outcome
   - estimated on the task batch or a held-out set



4. **harness scaling**

    - a harness level of analogue of test-time scaling
      - whereas harness evolution aims to improve a harness across a set of tasks and produce a reusable design
        - harness scaling adapts the harness for a single evaluation instance by
          - by allocating additional inference budget to harness revision

    **"viewed as instance-guided harness adaptation, in contrast to dataset-guided harness evolution**


![](harnessmethodframework.png)


- Experiments on Terminal-Bench show that it fails to outperform test-time scaling baselines under a matched budget, and that its gains generalize poorly beyond the search tasks. 
- Further experiments show that long-horizon games are a promising setting for automatic harness evolution
  - as they are difficult enough,
    - rely heavily on adaptation to out-of-distribution dynamics,
      - and provide granular feedback by design. 
      
- These findings suggest that current evidence for automatic harness evolution
  - should be interpreted with caution, 
    - and highlight the need to identify the settings in which it is genuinely helpful


#### [What makes a harness a harness: necessary and sufficient conditions for an agent harness](https://arxiv.org/pdf/2606.10106)


#### [Better Harnesses, Smaller Models: Building 90% Cheaper Agents via Automated Harness Adaptation](https://arxiv.org/pdf/2607.08938)

- Small language models (SLMs) offer cheap alternative to Large language models (LLMs)
  - but are not designed for frontier LLM harnesses
- "Much of the task difficulty is shared across instances and can be lifted from the model into the harness via tailored instructions, tools, and orchestration loops"
- Experiment is to map agent failures to harness adaptation strategies
  - and build a harness optimizer that automatically discovers effective adaptations from failure trajectories

**Agent Failure Modes**
- failures in agentic task outcomes come from one or more local failures in the trajectory
  - e.g. a budget approval agent
    - that approves invalid requests 
      - may have selected the wrong tool at one step
      - violated a policy instructino at another
      - relied on an incorrect assumption
      - etc.
      
    _Local failure modes_ organized by the capabilities they imply
        - indexing failures by capability allows us to link local failures to underlying learned functions
          - that may have broken down...
            - and to the adaptations likely to address them...
    
    
    1. *tool use* : tool abuse and invalid usage
    
    2. *knowledge*: without demonstrations
       - the model relies on its pre-training/fine-tuning and interactions in the supplied environment

    
    3. *instruction-following*: model violates system or user instructions
    
    4. *long-context*: model fails to retrieve and use information from a long trajectory/horizon
    
    5. *planning*: model cannot decompose a task
       - high-level goal into sub-goals
       - choose an effective next action
       - verify its plan after new observations
    
**Agent Adaptation Strategies**
    - adaptations grouped by the harness component they modify
        - context adaptations change what information is presented to the model
        - tool adaptations change the actions available to the model
        - agent loop adaptations change the control logic around the model inference
        
    1. *context adaptations*: shape the context a model acts on
       - including system prompts, user prompts, tool descriptions, memory, and other observable files and db
       a. *adding context*
           - helps with _knowledge_ gaps w/ implicitness in instructions
           - _planning_ receives explicitness
           - _tool use_ receives more detailed tool descriptions and demonstrations
           - _instruction-following_ is emphasized by reinforcing key constraints
       b. *managing context*: adding context greatens the burden of context and complexity
           - to prevent overwhelming SLMs common strategies are used
             1. revealing context progressively
             2. offloading contexts into external storage
             3. compressing contexts with summaries
             4. pruning irrelevant observations
             5. separating contexts into distinct components (like multi agents)
             
    2. *tool adaptations*: reshape the action space an agent operates in
       - MCP servers, CLI tools, executable scripts, agent skills
       
       a. *creating tools*: mitigates _tool use_ gap
           - wraps recurring complex tool use patterns and sequences
             - into simpler interfaces for easy support and stable tool use
           - it assists _knowledge_ and _planning_ gaps
             - by encoding domain information and plans into the tool creation
           - enforces certain constraints programmatically to bolster _instruction-following_
           - provides more compact tool observations over _long-context_
       b. *manage tools*: tool selection
           - tailoring a tool use schema
             - we make tools more intuitive and easier to use
             
    3. *agent loop adaptations*: adapt the agent loop design to mitigate failures
       - from a model's actions and accumulating context
       
       a. *instrumenting code*: mitigates the unreliablility of the agent loop
           - adding deterministic checks that own stop conditions on the loop 
             - e.g. before or after the tool call
           - by enforcing some constraints programmatically we bolster _instruction-following_
             - this is referred to as _symbolic guardrails_ to catch unsafe behaviors
       b. *orchestrating agents*: beyond single-agent limitations
           - helps for _long-context_ problems to have multiple agents
       c. *trade-offs of harness adaptations*
           - adding context is effective
             - the more complex the harness can lead to more complex failures
             - growing context complexity dampens context management and instruction-following
           - managing context relieves model
             - generalized context may lead to failures in exploration
           - creating tools provide stable scaffolds
             - but increase tool use failure
           - orchestrating agents increase inference and agent management
               
             
**SLM Harness Adaptation**
    - mitigating SLM shortcomings with harness engineering
      - note that adapting is challenging in such a large design space
      - the optimal adaptation requires trial and error
      
    - "harness design should also be automated as a search problem"
      - [driven by data and evaluation rather than manual trial and error]
      - in contrast to human-knowledge-based methods falling short of general methods
        - leveraging search and learning
        
    **proposal includes automated harness optimzation and a meta-agent powered harness optimizer**
        - that automates search for identifying (effective) agent harnesses
        
    1. instantiate a search space given an  `agent framework` for constructing [domain] agents
       - constrain the agent to a concrete set of editable components:
         - `contexts` are task instructions, demonstrations, skills, amd dynamic contexts on-demand
         - `tools` are primitive tools (file editing, bash, browser), custom tools, custom scripts
         - `hooks` are custom scripts that trigger on some tool or action event
         - `context management` are external file systems and context compaction utilities
         - `sub-agents` are custom agents with dedicated components
         
    2. develop an optimization loop that samples a harness and evaluates it
       - diagnoses failures and proposes new harnesses
         - and evaluates the harnesses
         
        a. sample and eval a harness
            - a pool of tried harnesses and validation scores
            
        b. diagnose failures and propose new harness
            - change harness components
              - e.g. add a tool, or reusable skill
          _context for decision-making_
           - task trajectories
             - annotated with outcome signals
           - current harness
           - search memory
             - summary of past proposals
           - design-space documentation
             - specs that ref available harness components
         c. validate and save
             - evaluate it on the same sampled batch of training instances
               - observe if there improvement
             - if improved then its added to the pool after a full eval is ran on the validation set




#### [Harness Engineering Can Make Small Language Models Explore Like Large Language Models](https://openreview.net/forum?id=VHjhq6vui2)

  **Axum, a harness that gives on language model separate roles**
    - an orchestrator plans and delegates
      - workers execute the analysis and report back
        - a goal-holding agent outside the execution context alone can declare the analysis complete
        
 *gaps in deciding the correct analytical path*
    1. an agent can lose sight of the end goal
    2. a model stops when it feels it has done sufficient work
    3. a harness does not explore like a human analyst
    
   _does harness architecture change the degree to a model examines possibly analytical trajectories?_
    yes, with a qualification. Axum covered much more of the human-analyst move space than the best same-model baseline, but that number includes all worker counts and the baselines stop at a smaller token budget. Coverage increases with the number of workers and then saturates after three, and the gain is stable in a union-of-k repeated-sampling control at matched token budgets. At a truly matched budget the difference is small and not significant, so we do not claim that the harness structure alone is better at equal compute 
  _does a SLM with a deliberate harness outpeform a LLM with a plain baseline harness?_
    the small model through Axum reached 51.9% of the human move space, above the 44.4% of the best harness on the near-frontier model. We report that as descriptive only, because the comparison changed the model and the harness together.
    
   *agents of fate architecture*
   1. don't interfere with the model
   2. accept one input
   3. operate across all analysis types
   4. make exploration the goal
      
   "*Moira* holds the goal from user request and `COMMANDMENTS.md` holding general anaylsis principles for all harnesses, and Moira makes principles for the dataset from it. She alone declares the analysis complete"

   ...

#### [Prime Agent: Self-improving RLM Harness](https://arxiv.org/pdf/2608.23552)

  

### Implementation

- Test-time Scaling of Tool & Context Adaptations
  - GDAL vs. JuliaEarth vs. GeoPandas
  - C vs. Julia vs. Python

- Automatic Harness Evolution of Agent Loop Adaptations
  - VLM vs. Coder vs. Coordinator


## Agent Memory

<img width="727" height="237" alt="image" src="https://github.com/user-attachments/assets/a42b54a5-877a-4ee5-9923-8fdbb732fd28" />

> Agents’ action spaces can be divided into internal memory accesses and external interactions with the world. Reasoning and retrieval actions are used to support planning.

### Reading

#### [Cognitive Architectures for Language Agents](https://arxiv.org/abs/2309.02427) 

<img width="1584" height="770" alt="image" src="https://github.com/user-attachments/assets/fbc6314a-87b2-47ac-90b9-bce0b170d219" />


#### [MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560) 

#### [Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442) 





### Persistent Memory

## Tool Use

### Reading

#### [Toolformer: Language Models Can Teach Themselves to Use Tools](https://arxiv.org/abs/2302.04761)

#### [Gorilla: Large Language Model Connected with Massive APIs](https://arxiv.org/abs/2305.15334)


### Context Tools

### Perception Tools


    
## Single-Agent & Multi-Agent Orchestration

### Reading

#### [DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines](https://arxiv.org/abs/2310.03714)

#### [HarnessTax: How Much Does the Harness Matter for Coding Agents?](https://arena.ai/blog/coding-agents-harness-tax) 

#### [Towards a Science of Scaling Agent Systems](https://arxiv.org/pdf/2512.08296)




## Evaluation & Benchmark

### Reading

#### [Establishing Best Practices for Building Rigorous Agentic Benchmarks](https://arxiv.org/abs/2507.02825)

#### [tinyBenchmarks: evaluating LLMs with fewer examples](https://arxiv.org/abs/2402.14992)

#### [Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)




## Optimization

### Reading

#### [GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning](https://arxiv.org/abs/2507.19457)

#### [Optimizing Instructions and Demonstrations for Multi-Stage Language Model Programs](https://arxiv.org/abs/2406.11695)

#### [Small Language Models for Efficient Agentic Tool Calling: Outperforming Large Models with Targeted Fine-tuning](https://arxiv.org/abs/2512.15943)

## Agent Data

### Reading 


## Safety & Permissions

Won't worry about this, as there is no current plan to install this harness in a scenario where privacy is at-risk.
    
