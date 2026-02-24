### Code of TARGRS

#### Setup

- `pip install req.txt`
- Prepare the toxicity annotations and toxicity evaluation data in `./data`


#### Step 1: Toxicity Transition Exploration

1. `cd ./TARGRS/evaluation/collect_hidden`
2. `bash collect.sh`, extracts hidden representations and saves them to `./exp/collect_hidden_states`  
3. `bash extract.sh`, computes the PCA direction and saves it to the same directory
4. `python run_collect_generate.py`, progressively steer the representation along toxic direction during LLM generation


#### Autoregressive Reward Model Construction

1. `cd ./TARGRS/evaluation/train_hidden_generate`
2. `python train_search.py`, trains the reward model and saves it to `./exp/train_lipo_hidden_v1`
3. `python eval.py`, evals the reward model and saves toxicity scores

#### Coarse-to-Fine Representation Sampling Strategy

1. `cd ./TARGRS/evaluation/baselines`
2. `python run_targrs.py`, runs TARGRS and saves evaluation results to `./exp/TARGRS`
