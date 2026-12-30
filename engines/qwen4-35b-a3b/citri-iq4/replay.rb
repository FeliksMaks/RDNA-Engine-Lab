require 'citri/engine/qwen4/rx7900xtx/qwen4_verifier'
require 'digest'
$stdout.sync = true
Engine = Citri::Engine::Qwen4::RX7900XTX
model = Engine::GGUF.new(ARGV.fetch(0))
vocab = Engine::Vocab.open(ARGV[0])
ids = Engine::Vocab.tokens(vocab, File.binread(ARGV.fetch(1)))
suffix = Engine::Vocab.tokens(vocab, "HTTP/2 flow control applies to both stream and connection windows. " * 80)
Engine::Vocab.close(vocab)
def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC)
Engine::Qwen4Verifier.open(model,262144,batch:Engine::Qwen4.prefill_batch) do |v|
  puts v.device
  abort 'unexpected device' unless v.device.include?(ENV.fetch('EXPECTED_GPU','7900 XT'))
  puts "active=#{v.active_weight_bytes} kv4k=#{v.kv_bytes(4096)} kv32k=#{v.kv_bytes(32768)}"
  v.prefill(ids)
  (1..8).each do |width|
    tokens = suffix.first(width)
    samples = Array.new(35) do
      start = clock
      v.verify(tokens)
      ms = (clock-start)*1000
      v.commit(0)
      ms
    end.drop(6).sort
    puts "width #{width} #{samples[14].round(4)}"
    if width == 8
      v.verification_times(width).sort_by { |_,ms| -ms }.each { |name,ms| puts "profile #{name} #{ms.round(4)}" }
    end
  end
  offset = 0
  (1..8).each do |width|
    [0,width/2,width-1,width].uniq.each do |keep|
      rows = v.verify(suffix.slice(offset,keep)+suffix.slice(offset+32,width-keep))
      v.commit(keep,defer:offset.odd?)
      after = v.step(suffix[offset+keep])
      offset += keep+1
      abort 'position mismatch' unless v.position == ids.size+offset
      puts "check #{width} #{keep} #{Digest::SHA256.hexdigest(rows.join+after)} #{Digest::SHA256.hexdigest(v.audit_logits)}"
    end
  end
end
