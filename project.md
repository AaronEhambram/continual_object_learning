# Continual Object Learning from RGB-D Observations

## Objective

Build a system that discovers unfamiliar physical objects, remembers them across sessions and learns their names from a person. Each encounter should improve what the system knows while leaving earlier decisions open to correction.

**Target demonstration.** A person picks up an unfamiliar red screwdriver and names it. In a later session, the system recognizes the same screwdriver from a different angle. When shown a blue screwdriver, it can suggest the same category while keeping the two physical tools distinct. If the evidence is ambiguous, it asks for another view or human confirmation.

## Scope and design principles

- Use a handheld ASUS Xtion indoors. A person moves the camera and manipulates objects without a prescribed sequence. Start with a fixed camera to isolate object motion.
- Focus initially on rigid objects. Leave autonomous robot control, navigation and manipulation planning outside this phase.
- Discover objects without a predefined class list or object count. Keep uncertain boundaries and identities open to revision.
- Treat shared motion as evidence of possible attachment. A cup on a moving book can travel with it until someone lifts the cup. Stationary regions provide little evidence about attachment.
- Keep observations, physical instances and semantic categories separate. A name can be added after discovery.

## Data flow

```mermaid
flowchart TD
    A["RGB-D frames and calibration"] --> B["SP1 · Segment and track objects"]
    B --> C["SP2 · Represent each observation"]
    C --> D["SP3 · Compare with stored instances and categories"]
    M["SP2 · Persistent object memory"] --> D
    D --> E{"Recognition outcome"}
    E -->|Known instance| F["Add a verified observation"]
    E -->|New instance| G["Create a record with an optional category"]
    E -->|Uncertain| H["Request another view or human input"]
    H --> D
    F --> M
    G --> M
```

SP0 supports all three subprojects. Recorded sequences allow repeatable experiments. Manually segmented observations let SP2 and SP3 progress while SP1 is under development.

## SP1 – Object discovery

**Objective.** Determine which visible regions move independently, even when the camera also moves. Maintain object tracks as evidence accumulates.

| ID | Work package | Objective |
|---|---|---|
| SP1.1 | Sensor acquisition | Capture synchronized RGB and depth images, timestamps and camera calibration. |
| SP1.2 | Sensor preprocessing | Register depth to RGB, flag missing measurements, filter noise and generate organized point clouds. |
| SP1.3 | Ego-motion estimation | Estimate the camera’s six-degree-of-freedom motion using the static environment and flag unreliable estimates. |
| SP1.4 | Geometric segmentation | Propose surface patches using depth discontinuities, normals and curvature. |
| SP1.5 | Visual segmentation | Suggest object boundaries from color, texture and learned visual features. |
| SP1.6 | Correspondence estimation | Match visible points and patches across frames and reject inconsistent matches. |
| SP1.7 | Scene flow estimation | Estimate 3D surface motion after accounting for camera motion. |
| SP1.8 | Rigid-body motion segmentation | Group regions that follow a common rigid transformation and separate incompatible motions. |
| SP1.9 | Physical connectivity estimation | Update hypotheses about rigid attachment using relative motion across interactions. |
| SP1.10 | Temporal segmentation fusion | Combine visual, geometric and motion evidence to revise previous splits and merges. |
| SP1.11 | Occlusion handling | Distinguish temporary occlusion, departure from view and newly exposed surfaces. |
| SP1.12 | Object tracking | Preserve temporary track IDs across frames and short occlusions. |
| SP1.13 | Segmentation uncertainty | Quantify uncertainty in boundaries, motion assignments and attachment hypotheses. |

**Output.** Each track carries a temporary ID, timestamped masks, segmented point clouds, estimated poses and motion, connectivity hypotheses and confidence estimates. A track ID is valid within a sequence. SP3 resolves identity across sessions.

## SP2 – Object representation and memory

**Objective.** Preserve multiple views of each physical object and generalize across related instances without losing their individual identities.

| Level | Example | Stored information |
|---|---|---|
| Observation | A side view of the red screwdriver | Mask, RGB-D crop, pose, timestamp and descriptors |
| Instance | The red screwdriver seen yesterday | Persistent ID, linked observations, geometry and physical properties |
| Category | Screwdriver | Names, examples and variation across instances |

| ID | Work package | Objective |
|---|---|---|
| SP2.1 | Object data model | Define identifiers and relationships for observations, instances and categories. |
| SP2.2 | Object coordinate system | Represent geometry in an object frame and preserve ambiguity for symmetric shapes. |
| SP2.3 | Multi-view registration | Align partial views of an instance and estimate alignment quality. |
| SP2.4 | Incremental 3D reconstruction | Fuse aligned surfaces into an object model while retaining coverage information. |
| SP2.5 | Geometric feature extraction | Describe dimensions, shape and local surface properties. |
| SP2.6 | Visual feature extraction | Encode appearance, texture and color from masked views. |
| SP2.7 | Multimodal representation | Combine visual and geometric descriptors while retaining their separate quality estimates. |
| SP2.8 | Probabilistic object representation | Capture measurement uncertainty, variation across views and differences among category members. |
| SP2.9 | Physical property representation | Record observed motion constraints and relationships among components. |
| SP2.10 | Semantic knowledge representation | Associate names, categories and human descriptions with the relevant records. |
| SP2.11 | Object database | Persist models, observations, descriptors and relationships across sessions. |
| SP2.12 | Incremental memory update | Add verified observations while retaining earlier views and their origins. |
| SP2.13 | Category formation | Learn shared properties and variation from confirmed examples of a category. |
| SP2.14 | Memory consolidation | Reduce redundancy, resolve conflicting labels and undo incorrect associations. |

**Output.** A searchable database that links each persistent object ID to its observations, model, descriptors, physical relationships, optional labels and revision history.

## SP3 – Object recognition

**Objective.** Decide whether a new observation shows a known instance, a new member of a known category or an unfamiliar category. Defer the decision when evidence is insufficient.

| ID | Work package | Objective |
|---|---|---|
| SP3.1 | Query representation | Encode incoming tracks using the same feature definitions as stored observations. |
| SP3.2 | Candidate retrieval | Retrieve plausible matches from the database for detailed comparison. |
| SP3.3 | Visual similarity estimation | Compare appearance across viewpoints and lighting conditions. |
| SP3.4 | Geometric similarity estimation | Compare shape, dimensions and surface descriptors under partial visibility. |
| SP3.5 | Geometric verification | Align partial geometry with candidate models and assess overlap and residuals. |
| SP3.6 | Multimodal similarity fusion | Combine appearance, geometry and context according to evidence quality. |
| SP3.7 | Instance recognition | Decide whether the observation matches a specific stored physical object. |
| SP3.8 | Category recognition | Assign a likely category to an unfamiliar instance when supported by examples. |
| SP3.9 | Novelty detection | Detect observations outside known instances and categories. |
| SP3.10 | Recognition uncertainty | Estimate confidence and retain competing identities when evidence is ambiguous. |
| SP3.11 | Temporal recognition fusion | Combine evidence across successive viewpoints before committing to an identity. |
| SP3.12 | Contextual reasoning | Use location, nearby objects and history as supporting evidence. |
| SP3.13 | Human-assisted learning | Ask for a name, category, identity confirmation or additional view as needed. |
| SP3.14 | Recognition feedback | Send verified associations and corrections to SP2 for future retrieval. |

**Output.** Ranked instance and category candidates, confidence, supporting observations and a proposed memory update.

| Recognition outcome | Memory action |
|---|---|
| Known instance | Add the verified view to the existing record. |
| New instance of a known category | Create a separate instance linked to that category. |
| Unfamiliar category | Create a provisional instance and ask what it is called. |
| Ambiguous identity or limited visibility | Retain alternatives and seek more evidence before merging records. |
| Incorrect prior association | Reassign affected observations and rebuild the relevant summaries. |

## SP0 – Infrastructure and evaluation

**Objective.** Make each experiment reproducible and allow alternative algorithms to be compared on the same observations.

| ID | Work package | Objective |
|---|---|---|
| SP0.1 | Software architecture | Define module interfaces, coordinate frames, units and ID lifetimes. |
| SP0.2 | Development environment | Document a reproducible Ubuntu, ROS 2 Humble, C++ and Python setup. |
| SP0.3 | Data recording | Save synchronized streams, calibration and session metadata. |
| SP0.4 | Data replay | Replay recorded inputs in timestamp order for repeatable offline comparison. |
| SP0.5 | Visualization | Inspect masks, motion estimates, object tracks, reconstructions and recognition candidates. |
| SP0.6 | Ground truth | Annotate selected frames with masks, instance IDs and category labels for evaluation. |
| SP0.7 | Performance evaluation | Measure accuracy, robustness, processing time and memory use. |
| SP0.8 | Experiment management | Link each run to dataset versions, code revisions, parameters and results. |
| SP0.9 | Automated testing | Cover individual modules, interfaces and regression cases with repeatable tests. |
| SP0.10 | Documentation | Record assumptions, mathematical models, design choices and experimental findings. |

## Milestones

Each milestone describes a demonstration. The order allows parallel work on discovery and memory.

| ID | Demonstration | Subproject |
|---|---|---|
| M1 | Record and replay calibrated RGB-D observations. | SP0, SP1 |
| M2 | Segment one moving object with a fixed camera. | SP1 |
| M3 | Separate several independently moving objects. | SP1 |
| M4 | Compensate for camera motion in a static scene, then repeat with a moving object. | SP1 |
| M5 | Revise object boundaries after repeated interactions reveal independent motion. | SP1 |
| M6 | Reconstruct an object from multiple viewpoints. | SP2 |
| M7 | Store an unnamed object and reload its record after restarting the system. | SP2 |
| M8 | Recognize the same instance from a held-out viewpoint. | SP3 |
| M9 | Recognize an object removed and reintroduced in a later session. | SP3 |
| M10 | Distinguish known instances, new category members and unfamiliar categories. | SP2, SP3 |
| M11 | Learn and recall names and categories supplied by a person. | SP2, SP3 |
| M12 | Measure how recognition improves over successive sessions while checking retention of older objects. | All |

## First experiment and evaluation

Fix the Xtion above a table. Record a stationary scene, then move one object by hand while leaving the others in place. Annotate a few frames, marking the hand separately. Replay the sequence and compare the predicted object mask with the reference before introducing camera motion.

Next, move a book with a cup on top, then lift the cup separately. Check whether the system revises its initial grouping after observing relative motion. Repeat with a moving camera.

| Area | Measures |
|---|---|
| Discovery | Mask intersection over union, false splits and merges, track ID switches |
| Memory | Reconstruction coverage, duplicate instance records, storage per instance |
| Recognition | Cross-session instance accuracy, category accuracy on unseen instances, false matches on unknown objects |
| Continual learning | Accuracy on held-out views after each session, retention on earlier objects, human questions per object |

Keep evaluation observations separate from memory updates until scoring is complete. Compare the growing database against a frozen copy from the first session to isolate the benefit of accumulated experience.
