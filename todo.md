- we can make informed decisions about flags by looking at model architecture, gpu family, etc. which other things?

- generate_variants requires smarter generation (based on envs and flags)

- ask to pull model if not present
- look at users usecase and match to metric?
- watch vllm logs and adjust as indicated
- how to estimate if model will fit?

we want to convert our skill pipeline to this:
1. user comes with model, looks for best deployment strategy for their hardware
2. first determine if model is runnable on system - gpu only - we already have code for this
3. retireve default vllm recipe for the model x gpu combi from @vendor, if it exists
4. go through vllm serve flags + envs and determine how to set them according to the guide.md (we didnt create this file yet)
5. try both configs, evaluate them based on speed and quality metrics via Docker image
6. return report + suggestions for next runs

run these after filtering the engine flags and env vars:

- we want one unified guide which we will use to tweak all of the flags and env variables of vllm. for each flag and env, we want a description which will guide this decision. if available, use the vllm official ones. when those are absent, indicate so and let it as a gap. do not make any assumptions. use @/home/aturcu/projects/auto-vllm/research/vllm-env-vars.md @/home/aturcu/projects/auto-vllm/research/vllm-engine-args.md

- for the missing ones, use the other research to create a description. indicate when a description is inferred from research instead of official vllm. use all .md files of the repo and do not make any assumptions.


- there are a lot of variables, we should filter them on importance 