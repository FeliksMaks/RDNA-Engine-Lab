require 'citri/engine/qwen4/rx7900xtx/prompt_cache'
require 'digest'
$stdout.sync = true
Engine = Citri::Engine::Qwen4::RX7900XTX
model = Engine::GGUF.new(ARGV.fetch(0))
vocab = Engine::Vocab.open(ARGV[0])
cache = Engine::PromptCache.new(model,vocab,262144,draft:ARGV.fetch(1),ram_mib:4096)
sampling = Engine::Sampling.new(temperature:0.0,reasoning:'off',presence_penalty:0)
def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC)
# Freeze only the width choice during controlled runs. The normal mode uses
# Citri's unmodified feedback loop, which depends on wall clock measurements.
module WidthTrace
  def self.begin_task(name)
    @path = ENV.fetch('LAB_TRACE','')+"-#{name}.txt"
    @choices = []
    @replay = File.read(@path).split.map(&:to_i) if ENV['LAB_MODE']=='replay'
  end
  def self.next_choice
    @replay&.fetch(@choices.size)
  end
  def self.add(n)
    @choices << n
    n
  end
  def self.finish
    abort 'width mismatch' if @replay && @replay != @choices
    File.write(@path,@choices.join(' ')) if ENV['LAB_MODE']=='record'
    puts "choices #{@choices.size} #{Digest::SHA256.hexdigest(@choices.pack('C*'))}"
  end
  def choose(confidences,cutoff)
    n = ENV['LAB_FIXED']=='1' ? confidences.length : WidthTrace.next_choice
    return WidthTrace.add(super) unless n
    raise 'invalid width' unless n.between?(0,confidences.length)
    @selected=confidences.first(n)
    WidthTrace.add(n)
  end
end
Engine::DFlash2::AdaptiveWindow.prepend(WidthTrace)
tasks = {
  warm: 'List eight colors.',
  python: 'Write a complete Python module implementing a thread-safe LRU cache with TTL expiry, type hints and pytest tests.',
  story: 'Write a story (about 400 words) about an old lighthouse keeper and a signal from a sunken ship.',
  json: 'Return a JSON array of 15 fictional employees with fields id, name, email, department, salary, start_date.',
  edit: "Return this whole file unchanged except: rename the class to FastCache and add a clear() method.\n```python\n"+File.read('../../edit.py')+"\n```"
}
begin
  if ENV['LAB_LONG']=='1'
    tasks.select! { |k,_| k==:warm }
    [4096,32768].each { |n| tasks[n.to_s]='Write a report about the following network events.' }
  end
  cache.allocate(sampling)
  tasks.each do |name,prompt|
    WidthTrace.begin_task(name)
    ids=Engine::Vocab.tokens(vocab,sampling.format_prompt(prompt))
    if name.is_a?(String) && name.to_i.positive?
      filler=Engine::Vocab.tokens(vocab,"At noon the local network recorded a temporary route change. " * 4000)
      ids.insert(6,*filler.first(name.to_i-ids.length))
      abort 'bad length' unless ids.length==name.to_i
    end
    result=[]
    first=nil
    start=clock
    cache.generate(ids,name==:warm ? 32 : 400,sampling:sampling,seed:1,reuse:false) do |id|
      first ||= clock
      result << id
    end
    stop=clock
    WidthTrace.finish
    abort 'no output' if result.size<2
    puts "decode #{name} #{ids.size} #{result.size} #{((result.size-1)/(stop-first)).round(2)} #{Digest::SHA256.hexdigest(result.pack('L*'))} ttft_ms=#{((first-start)*1000).round(2)}"
  end
ensure
  cache.close
  Engine::Vocab.close(vocab)
end
