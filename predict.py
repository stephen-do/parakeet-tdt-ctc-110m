import nemo.collections.asr as nemo_asr
asr_model = nemo_asr.models.ASRModel.restore_from("/home/ubuntu/parakeet_tdt_ctc_110m/nemo_experiments/Conformer-Hybrid-Transducer-CTC-BPE/2025-08-29_11-46-13/checkpoints/Conformer-Hybrid-Transducer-CTC-BPE.nemo")
import time
start = time.time()
response = asr_model.transcribe(['/home/ubuntu/work/clean_dataset_vpb/audio/archive/tts_dataset_best_call_agent_audio/tts_dataset_best_call_agent_audio/wavs/E_thaond3_D_2025-03-07_H_142534_020_CLID_0333265836___000066326___right___000070218.wav'])
end = time.time()
print(end - start)
print(response)