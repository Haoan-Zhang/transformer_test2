const sections = [
  {
    id: 'transformer-overview',
    number: '1',
    title: 'Transformer 预训练架构',
    conceptHtml: `
      <section class="card hero-card">
        <p>这一节不只是解释“Transformer 是注意力模型”，而是把<strong>预训练架构、训练目标、信息流方向和下游能力</strong>连在一起讲清楚。用户点进来，应该能回答四件事：Transformer 为什么能替代 RNN；预训练时到底在学什么；为什么会分出 encoder-only、decoder-only、encoder-decoder 三条路线；为什么今天的通用大模型大多走 decoder-only。</p>
      </section>

      <article class="card section-card">
        <div class="kicker">概念速通</div>
        <h2>Transformer 预训练架构</h2>
        <p>Transformer 的核心不是“用了 attention”这么一句空话，而是它把序列建模从“按时间步串行传播隐藏状态”改成了“让每个 token 直接根据上下文里所有可见 token 计算依赖关系”。在原始论文里，它是一个标准的 encoder-decoder 结构：编码器负责把输入序列编码成上下文化表示，解码器负责基于已生成前缀和编码器输出一步步生成目标序列。这个架构最早是为机器翻译提出的，但它真正引爆大模型时代的原因，是它非常适合做大规模自监督预训练。官方结构图最能说明这一点，所以这一节直接放原始论文图，而且把图缩到网页阅读常见尺度，不再占满整屏。</p>

        <figure class="figure-card medium">
          <img src="assets/transformer-overview-official.png" alt="Transformer 官方结构图" />
          <figcaption><strong>官方图：</strong>《Attention Is All You Need》里的 Transformer 总体结构图。看这张图时，不要只记住 encoder 和 decoder 两个大框，而要重点看 <strong>多头注意力、位置编码、前馈网络、残差连接、层归一化</strong> 如何组合成一个标准层。预训练架构的差异，很多时候就是从这里裁剪或重组出来的。</figcaption>
        </figure>

        <p>预训练时，模型并没有人工标签，而是在原始文本上自动构造训练信号，所以更准确地说，大模型预训练通常属于<strong>自监督学习</strong>。如果模型是 decoder-only，它会做下一个 token 预测；如果模型是 encoder-only，它常常做被遮盖 token 恢复；如果模型是 encoder-decoder，它更像在做“损坏输入 → 恢复输出”的 text-to-text 去噪。也就是说，<strong>架构决定可见信息流，训练目标决定模型学什么，下游推理方式决定这条路线是否划算</strong>。</p>

        <div class="formula-card">
          <div class="formula-title">注意力计算的标准形式</div>
          <p>单头注意力的标准公式如下。这里必须按教材写清楚，而不是只写一句 “QKV”。</p>
          <div class="equation">\[
            \mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^{\mathsf T}}{\sqrt{d_k}}\right)V
          \]</div>
          <p>其中，<strong>Q</strong> 是查询矩阵，<strong>K</strong> 是键矩阵，<strong>V</strong> 是值矩阵，<strong>d_k</strong> 是键向量维度。先做点积相似度，再除以 \(\sqrt{d_k}\) 避免数值过大导致 softmax 过尖，最后用注意力权重对值向量加权求和，得到新的上下文化表示。</p>
        </div>

        <p>真正决定预训练路线的，不是上面这条公式本身，而是“每个位置到底允许看见哪些 token”。如果每个位置能同时看左边和右边，那更适合做理解型表示学习；如果每个位置只能看左边前缀，那更适合做自回归生成。今天主流通用大模型大量采用 decoder-only，本质上不是因为 encoder 不强，而是因为<strong>通用基础模型的核心使用方式是开放式生成</strong>，而 decoder-only 的训练方式和推理方式完全一致。</p>

        <div class="table-card">
          <table>
            <thead>
              <tr>
                <th>路线</th>
                <th>可见信息流</th>
                <th>常见预训练目标</th>
                <th>代表模型</th>
                <th>更擅长什么</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Encoder-only</td>
                <td>双向</td>
                <td>Masked Language Modeling</td>
                <td>BERT、RoBERTa</td>
                <td>理解、匹配、检索、分类</td>
              </tr>
              <tr>
                <td>Decoder-only</td>
                <td>单向自回归</td>
                <td>Causal Language Modeling</td>
                <td>GPT、LLaMA、BLOOM</td>
                <td>开放式生成、对话、代码补全</td>
              </tr>
              <tr>
                <td>Encoder-Decoder</td>
                <td>输入双向，输出单向</td>
                <td>Text-to-Text 去噪</td>
                <td>T5、BART</td>
                <td>翻译、摘要、条件生成</td>
              </tr>
            </tbody>
          </table>
        </div>

        <div class="formula-card">
          <div class="formula-title">三类预训练目标的标准写法</div>
          <div class="equation small">\[
            \mathcal{L}_{\mathrm{CLM}}(\theta) = -\frac{1}{N} \sum_{i=1}^{N} \sum_{t=1}^{T_i} \log p_{\theta}\!\bigl(x_{i,t} \mid x_{i,1}, x_{i,2}, \ldots, x_{i,t-1}\bigr)
          \]</div>
          <div class="equation small">\[
            \mathcal{L}_{\mathrm{MLM}}(\theta) = -\frac{1}{M} \sum_{m \in \mathcal{M}} \log p_{\theta}\!\bigl(x_m \mid x_{\setminus \mathcal{M}}\bigr)
          \]</div>
          <div class="equation small">\[
            \mathcal{L}_{\mathrm{seq2seq}}(\theta) = -\sum_{t=1}^{T_y} \log p_{\theta}\!\bigl(y_t \mid x, y_1, y_2, \ldots, y_{t-1}\bigr)
          \]</div>
          <p>第一条是自回归语言模型目标；第二条是掩码语言模型目标；第三条是条件生成目标。你面试里必须能解释这些符号分别代表什么，不能只会念缩写。</p>
        </div>

        <div class="callout-card">
          <h3>这一节最容易被追问的细节</h3>
          <p>第一，不要把“Transformer”与“decoder-only 大模型”画等号。Transformer 最初是完整的 encoder-decoder。第二，不要把“无监督预训练”和“自监督预训练”混用得太随意。在大模型语境里，很多所谓无监督，其实更准确地说是自监督。第三，不要只说 attention 并行，所以训练快；面试官往往会继续追问：并行的是训练阶段，推理阶段自回归生成仍然是逐步进行的。</p>
        </div>

        <div class="link-pills">
          <a href="https://arxiv.org/abs/1706.03762" target="_blank" rel="noreferrer">Transformer 原始论文</a>
          <a href="https://arxiv.org/abs/1810.04805" target="_blank" rel="noreferrer">BERT 论文</a>
          <a href="https://arxiv.org/abs/2005.14165" target="_blank" rel="noreferrer">GPT-3 论文</a>
        </div>
      </article>
    `,
    interview: [
      {
        q: '为什么说 Transformer 真正改变的是“信息交互方式”，而不只是把 RNN 换成了 attention”？',
        a: '因为 RNN 的核心是隐藏状态沿时间步串行传递，当前位置的信息只能通过层层递推传到远处；Transformer 则让每个 token 在同一层里直接与所有可见 token 计算相似度并聚合信息。它改变的是依赖建模的路径长度、训练并行方式和表示更新机制，所以影响远比“换个层类型”更大。',
        follow: '可以补一句：RNN 的时间复杂度不一定比 attention 差很多，但它的长距离依赖路径更长、训练并行性更差，这是 Transformer 大规模扩展时的根本优势。'
      },
      {
        q: '为什么点积注意力里要除以根号 d_k？如果不除会怎样？',
        a: '如果键向量维度 d_k 很大，Q 和 K 的点积方差会随维度增大，softmax 输入会变得很大，从而让输出分布过于尖锐，梯度容易饱和。除以根号 d_k 是为了把数值尺度拉回稳定范围。面试时别只说“防止梯度消失”，更准确的说法是“防止 softmax 过饱和，改善训练稳定性”。',
        follow: '如果继续追问，可以说明这是在假设 Q 和 K 各维独立同分布且均值为 0、方差为 1 时得到的尺度修正。'
      },
      {
        q: 'encoder-only、decoder-only、encoder-decoder 的根本差异到底是什么？',
        a: '根本差异不是“块数不一样”，而是信息流方向不同。encoder-only 通常双向可见，目标是学习上下文化表示；decoder-only 只能看历史前缀，目标是自回归生成；encoder-decoder 把输入和输出明确拆开，输入侧双向编码，输出侧单向生成，天然适合条件生成。',
        follow: '回答时最好顺带给出代表模型：BERT、GPT/LLaMA、T5/BART。'
      },
      {
        q: '为什么今天通用基础大模型大多选 decoder-only？',
        a: '因为它和开放式生成的使用方式一致。训练时根据前缀预测下一个 token，推理时同样如此，这种训练—推理一致性非常利于规模扩展和能力迁移。相比之下，encoder-only 更强在理解，encoder-decoder 更强在条件生成，但作为一个统一的通用生成底座，decoder-only 更自然。',
        follow: '可以再补充一句：这不是说另外两条路线落后，而是任务形态不同。'
      },
      {
        q: 'Transformer 的训练并行性强，为什么推理仍然会慢？',
        a: '训练阶段可以把整段 token 一起喂进去，并行计算各位置表示；但自回归生成时，第 t 个 token 必须等第 t-1 个 token 生成后才能继续，所以推理存在天然的序列依赖。KV Cache 只能减少重复计算，不能消灭自回归本身的逐步生成约束。',
        follow: '这类问题很常见，回答时要把“训练并行”和“推理串行”明确区分。'
      },
      {
        q: '为什么说大模型预训练通常更准确地属于自监督而不是无监督？',
        a: '因为训练标签并不是完全没有，而是从原始数据中自动构造出来。比如 next-token prediction 的标签就是下一个 token；MLM 的标签就是被遮盖的 token。它不依赖人工标注，但依然有明确监督信号，所以严格说更接近自监督。',
        follow: '很多面试官会故意看你会不会纠正“无监督”这个表述。'
      },
      {
        q: 'Transformer 里的多头注意力到底解决了什么问题？',
        a: '不是简单地“头越多越好”，而是让模型在不同子空间并行学习不同类型的依赖关系。一个头可能更关注局部搭配，一个头可能更关注句法边界，另一个头可能更关注长距离指代。多头机制提高了表示多样性，而不是只把单头做大。',
        follow: '如果对方追问头数是否越多越好，可以补充：头数太多会稀释每头维度，未必更优。'
      },
      {
        q: '位置编码为什么必要？没有位置编码会发生什么？',
        a: '因为纯注意力对输入 token 集合本身是置换等价的，也就是说如果不额外注入位置信息，模型无法区分 “A 在 B 前面” 和 “B 在 A 前面”。位置编码把顺序信息显式加入表示，模型才能学到语序、距离和结构关系。',
        follow: '继续追问时，通常会展开到绝对位置编码、相对位置编码和 RoPE。'
      },
      {
        q: '原始 Transformer 的 encoder-decoder cross-attention 在今天为什么没有出现在 GPT 这类模型里？',
        a: '因为 GPT 类模型不是在做“源序列 → 目标序列”的显式映射，而是在单一上下文流中持续生成。它不需要额外的 encoder 输出供 decoder 查询，所以可以只保留 masked self-attention 与前馈网络。',
        follow: '这题很容易和“decoder-only 更简单”混为一谈，回答时最好点出“任务形式不同”。'
      },
      {
        q: 'Transformer 预训练里最容易被忽略但实际上很重要的点是什么？',
        a: '不是某个花哨 trick，而是“架构、目标、数据、推理方式”四者之间的匹配。很多回答只谈结构，不谈为什么这个结构适合这个预训练目标，也不谈为什么这个目标适合目标应用，面试官一般不会满意。',
        follow: '结束时可以主动总结：架构决定可见性，目标决定学习信号，推理方式决定工程代价。'
      }
    ]
  },
  {
    id: 'encoder',
    number: '2',
    title: '编码器部分',
    conceptHtml: `
      <section class="card hero-card">
        <p>编码器部分最容易被讲成“BERT 很擅长理解”。这句话没有错，但远远不够。真正要讲清楚的是：编码器层内部到底怎么流动信息；为什么双向上下文对理解任务有优势；为什么它不天然适合开放式生成；BERT 的 MLM 到底怎么构造样本；NSP 为什么后来被很多工作弱化。</p>
      </section>

      <article class="card section-card">
        <div class="kicker">概念速通</div>
        <h2>编码器部分</h2>
        <p>一个标准 Transformer 编码器层由四件事组成：<strong>多头自注意力、残差连接、层归一化、前馈网络</strong>。其中最核心的是“自注意力”三个字：当前位置的表示更新，不再只依赖一个固定方向的隐状态，而是同时聚合其他可见 token 的信息。对编码器来说，“可见”通常意味着整段输入里左右两边的 token 都能看到，因此它天然形成的是双向上下文表示。</p>

        <div class="figure-row">
          <figure class="figure-card small">
            <img src="assets/transformer-encoder-official.png" alt="Transformer 编码器官方图" />
            <figcaption><strong>官方图：</strong>原始 Transformer 里的编码器子层。用户看这张图时，重点不是记模块名字，而是记住一层里先做 <strong>multi-head self-attention</strong>，再做 <strong>position-wise feed-forward network</strong>，两步外面都有 <strong>Add &amp; Norm</strong>。</figcaption>
          </figure>
          <figure class="figure-card small">
            <img src="assets/bert-arch-compare.png" alt="BERT 预训练与微调官方图" />
            <figcaption><strong>官方图：</strong>BERT 论文中的预训练与下游任务适配示意。它能帮助读者理解：编码器学到的是上下文化表示，后面只要接上很轻的任务头，就能迁移到分类、序列标注、问答等任务。</figcaption>
          </figure>
        </div>

        <p>编码器式预训练最重要的代表是 BERT。BERT 并不是在做“根据左边预测右边”，而是在做 <strong>Masked Language Modeling</strong>：先从输入里随机抽取一部分 token，把它们替换成 [MASK]、随机词或原词本身，然后要求模型恢复原始 token。其标准损失可以写成：</p>

        <div class="formula-card">
          <div class="formula-title">掩码语言模型的标准目标</div>
          <div class="equation">\[
            \mathcal{L}_{\mathrm{MLM}}(\theta) = -\frac{1}{|\mathcal{M}|} \sum_{m \in \mathcal{M}} \log p_{\theta}\bigl(x_m \mid x_{\setminus \mathcal{M}}\bigr)
          \]</div>
          <p>这里，\(\mathcal{M}\) 表示被选中遮盖的位置集合，\(x_m\) 表示这些位置的真实 token，\(x_{\setminus \mathcal{M}}\) 表示其余可见 token。注意，监督信号来自原始文本本身，所以它属于自监督，而不是人工标注监督。</p>
        </div>

        <p>为什么这种目标适合理解任务？因为模型在恢复某个被遮盖 token 时，能够同时利用左边和右边上下文。例如在句子 “The bank is on the river ___” 里，右边的“river”会帮助模型判断 bank 更可能是“河岸”而不是“银行”。这种双向消歧能力，对于分类、匹配、抽取和检索都非常重要。也正因为这样，编码器输出的是<strong>上下文化表示</strong>，而不是简单的静态词向量。</p>

        <p>但双向可见性也意味着一个根本限制：如果你要求它做开放式生成，就会发生“偷看未来”问题。生成第 t 个 token 时，如果模型能看到第 t+1 个 token，那训练目标就失真了。所以 encoder-only 模型很适合做理解、表示和匹配，不天然适合做自由生成。这不是能力高低，而是信息流方向不同。</p>

        <div class="callout-card">
          <h3>面试里必须讲到的 BERT 细节</h3>
          <p>BERT 原始训练里，15% 的 token 会被选中做 MLM；被选中的位置中，大约 80% 被替换成 [MASK]，10% 被替换成随机 token，10% 保持原 token 不变。这样做是为了减轻预训练和下游使用时输入分布不一致的问题。另一个常考点是 NSP：原论文使用了 Next Sentence Prediction，但后续很多工作认为它不是性能提升的核心来源，所以像 RoBERTa 会弱化或去掉 NSP。</p>
        </div>

        <div class="table-card">
          <table>
            <thead>
              <tr>
                <th>编码器强项</th>
                <th>为什么强</th>
                <th>典型场景</th>
                <th>限制</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>语义理解</td>
                <td>双向上下文可同时建模左、右信息</td>
                <td>文本分类、情感分析、意图识别</td>
                <td>不适合开放式逐 token 生成</td>
              </tr>
              <tr>
                <td>文本匹配</td>
                <td>可学习句子级与 token 级交互表示</td>
                <td>相似度、检索、重排序</td>
                <td>生成场景需要额外设计</td>
              </tr>
              <tr>
                <td>序列标注</td>
                <td>每个位置都有上下文化表示</td>
                <td>NER、POS、抽取</td>
                <td>长文本计算成本较高</td>
              </tr>
            </tbody>
          </table>
        </div>

        <p>如果你把编码器部分只总结成“BERT 比较适合理解任务”，那是不够的。更完整的讲法应该是：<strong>编码器用双向信息流换来了高质量表示学习，但也因此牺牲了自由生成时的信息隔离；MLM 通过遮盖恢复学习上下文化表示；NSP 并不是核心亮点，真正核心是双向语义建模。</strong></p>

        <div class="link-pills">
          <a href="https://arxiv.org/abs/1810.04805" target="_blank" rel="noreferrer">BERT 论文</a>
          <a href="https://arxiv.org/abs/1907.11692" target="_blank" rel="noreferrer">RoBERTa 论文</a>
        </div>
      </article>
    `,
    interview: [
      { q: '为什么说编码器学到的是“上下文化表示”而不是普通词向量？', a: '因为同一个词在不同上下文里，编码器输出会不同。它不是给每个词分配一个固定向量，而是让当前位置表示在每一层通过注意力不断吸收上下文信息，因此同一个 token 在不同句子中会有不同语义表示。', follow: '回答时可以用 “bank” 在金融语境和河岸语境中的差异举例。'},
      { q: 'BERT 的 MLM 为什么不是把所有词都遮掉，而只是选一小部分位置？', a: '如果遮盖比例过高，输入语义会被破坏得太严重，模型恢复任务会过难；如果遮盖比例过低，训练信号又不够密。BERT 选择约 15% 的位置作为折中。', follow: '继续追问时，可以补充 80/10/10 的替换策略和预训练—下游分布差异。'},
      { q: '为什么 encoder-only 不适合直接做 ChatGPT 这种开放式生成？', a: '因为它在训练时允许当前位置看到左右两侧上下文，如果直接拿来逐 token 生成，就会出现未来信息泄漏。开放式生成要求第 t 个位置只能依赖 1 到 t-1 的前缀，这和双向编码器的信息流不一致。', follow: '不要回答成“因为它不会生成”，更准确的是“信息可见性不匹配”。'},
      { q: 'NSP 到底有没有用？为什么后续很多模型不强调它？', a: 'NSP 在 BERT 原论文里用于学习句间关系，但后续像 RoBERTa 的实验证明，移除 NSP 并配合更强的数据和训练策略，性能并不会变差，说明 NSP 不是 BERT 成功的核心因素。真正关键的是 MLM 带来的双向表示学习。', follow: '这题最好答成“不是完全没用，而是不是核心增益来源”。'},
      { q: '编码器里一层 self-attention 后面为什么还要接 FFN？', a: 'self-attention 负责跨 token 的信息交互，FFN 则更像对每个位置独立做非线性特征变换和通道混合。没有 FFN，层的表达能力会弱很多。可以把前者理解成“token 间通信”，后者理解成“token 内加工”。', follow: '这是很多面试官爱问的结构作用题。'},
      { q: '为什么 BERT 预训练时会加入 [CLS] 和 [SEP]？', a: '[CLS] 常用来承载整句表示，便于分类头读取；[SEP] 用于分隔句子或分隔片段，在句对任务和 segment embedding 中都很重要。它们不是语言本身的词，而是为预训练和下游任务接口服务的特殊标记。', follow: '如果被追问 segment embedding，也要讲清 A/B 句片段编码。'},
      { q: '编码器做检索时，为什么常用双塔或交叉编码器？两者差别是什么？', a: '双塔更适合大规模召回，因为 query 和 document 可以预先编码；交叉编码器让 query 与 document 在同一个编码器里做深交互，精度通常更高，但计算代价更大。编码器强项是表征与匹配，所以这类题很常见。', follow: '这题能体现你是否把编码器理解放到了真实系统里。'},
      { q: '如果面试官问“BERT 算不算大模型”，你怎么答？', a: '从历史语境看，BERT 是预训练语言模型时代的里程碑，但和今天动辄数十亿、数百亿参数的通用基础大模型相比，它更适合被称为“预训练语言模型”或“早期大模型路线代表”。关键不是纠结名字，而是清楚它的架构与目标。', follow: '回答时不要生硬争辩定义。'},
      { q: '为什么很多检索系统喜欢 encoder，而不是 decoder-only？', a: '因为检索本质上需要高质量语义表示与相似度计算，encoder 的双向表示更适合作为 embedding 底座。decoder-only 更擅长生成，但如果拿它做高效向量化检索，通常不如专门训练的 encoder 简洁高效。', follow: '把“任务目标不同”这一点说透，面试官会更满意。'}
    ]
  },
  {
    id: 'decoder',
    number: '3',
    title: '解码器部分',
    conceptHtml: `
      <section class="card hero-card">
        <p>解码器部分一定要把 <strong>causal mask、自回归目标、训练与推理一致性、KV Cache</strong> 讲清楚。很多人只会说“decoder-only 适合生成”，但讲不清到底为什么适合、它牺牲了什么、推理为什么仍然慢。</p>
      </section>

      <article class="card section-card">
        <div class="kicker">概念速通</div>
        <h2>解码器部分</h2>
        <p>解码器的核心任务不是“理解整段输入”，而是<strong>在已经看到的前缀条件下，预测下一个 token</strong>。原始 Transformer 解码器由三块组成：带因果掩码的自注意力、编码器—解码器交叉注意力、前馈网络。后来 GPT、LLaMA、BLOOM 这类 decoder-only 模型保留了 masked self-attention 和 FFN，但去掉了 cross-attention，因为它们不是在把一个独立源序列翻译成另一个序列，而是在单一上下文流中持续生成。</p>

        <div class="figure-row">
          <figure class="figure-card small">
            <img src="assets/transformer-decoder-official.png" alt="Transformer 解码器官方图" />
            <figcaption><strong>官方图：</strong>Transformer 解码器子层结构。要重点盯住 <strong>Masked Multi-Head Attention</strong> 这几个字，它决定了解码器训练时的信息流必须是单向的。</figcaption>
          </figure>
          <figure class="figure-card small">
            <img src="assets/bert_page_15.png" alt="BERT 论文页图" />
            <figcaption><strong>对照阅读：</strong>用 BERT 论文页图对比理解 encoder 路线，你会更清楚 decoder-only 的单向训练哲学和 encoder-only 的双向建模哲学究竟差在哪里。</figcaption>
          </figure>
        </div>

        <p>自回归语言模型的标准目标如下：</p>
        <div class="formula-card">
          <div class="formula-title">因果语言模型损失</div>
          <div class="equation">\[
            \mathcal{L}_{\mathrm{CLM}}(\theta) = -\frac{1}{N}\sum_{i=1}^{N}\sum_{t=1}^{T_i} \log p_{\theta}\bigl(x_{i,t} \mid x_{i,1}, x_{i,2}, \ldots, x_{i,t-1}\bigr)
          \]</div>
          <p>这里，模型在第 \(t\) 个位置只能依赖前 \(t-1\) 个 token。也正因为训练目标就是“根据历史预测未来”，所以推理时可以无缝采用同样的规则逐 token 生成，这就是很多通用大模型偏好 decoder-only 的根本原因。</p>
        </div>

        <p>真正保证这一点成立的，是 <strong>causal mask</strong>。如果当前位置能看到未来 token，训练时损失会被虚假地压低，模型学到的是“偷看答案”，而不是根据前缀建模语言分布。causal mask 本质上是一个上三角屏蔽矩阵，使得位置 \(t\) 只能关注小于等于 \(t\) 的位置。</p>

        <div class="formula-card">
          <div class="formula-title">因果掩码的注意力写法</div>
          <div class="equation">\[
            \mathrm{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^{\mathsf T} + M}{\sqrt{d_k}}\right)V
          \]</div>
          <p>其中，掩码矩阵 \(M_{ij}\) 在 \(j &gt; i\) 时取负无穷，在其余位置取 0。这样 softmax 后，未来位置的注意力权重就为 0。</p>
        </div>

        <div class="code-card">
          <div class="code-head">
            <span class="code-lang">python</span>
            <button class="copy-btn" type="button" data-copy-target="code-causal">复制</button>
          </div>
          <pre><code id="code-causal">import torch

T = 6
scores = torch.randn(T, T)
causal_mask = torch.triu(torch.ones(T, T), diagonal=1).bool()
scores = scores.masked_fill(causal_mask, float("-inf"))
attn = torch.softmax(scores, dim=-1)</code></pre>
        </div>

        <p>这段代码表达的就是：把上三角，也就是“未来位置”的打分，全部替换成负无穷。这样 softmax 之后，当前位置看不到未来位置。网页里代码块也按你的要求做成了接近 GPT 的样式：左上角显示语言，右上角一键复制。</p>

        <p>decoder-only 的另一个高频工程点是 <strong>KV Cache</strong>。生成第 t 个 token 时，历史 token 的 Key 和 Value 没必要重复计算，可以缓存下来，只计算新 token 对历史的注意力。这不会改变模型原理，但会显著改善推理速度。不过面试时不要把它讲成“让推理变成并行”，它只能减少重复计算，不能消除自回归本身的顺序依赖。</p>

        <div class="callout-card">
          <h3>这节经常被问到的细节</h3>
          <p>第一，decoder-only 的“训练与推理一致”是个非常强的卖点。第二，推理仍然是逐 token 的，因此 latency 会随着输出长度累积。第三，cross-attention 不在 GPT 类模型里出现，不是因为它“落后”，而是因为任务形式不需要。第四，面试官很喜欢追问：既然 decoder-only 单向可见，那它做理解是不是更差？更准确的答法是：它也能做理解，但不是以双向编码为主目标，它的表示学习方式和 encoder 不同。</p>
        </div>

        <div class="link-pills">
          <a href="https://arxiv.org/abs/2005.14165" target="_blank" rel="noreferrer">GPT-3 论文</a>
          <a href="https://arxiv.org/abs/2307.09288" target="_blank" rel="noreferrer">Llama 2 论文</a>
          <a href="https://huggingface.co/docs/transformers/en/kv_cache" target="_blank" rel="noreferrer">Hugging Face KV Cache 文档</a>
        </div>
      </article>
    `,
    interview: [
      { q: '为什么 decoder-only 的训练目标和推理方式是一致的，这有什么价值？', a: '训练时它学的是“给定前缀预测下一个 token”，推理时同样根据前缀一步步生成，所以不存在目标错位。这个一致性让预训练能力能更自然地迁移到对话、写作、代码补全等生成任务，是 decoder-only 成为通用基础模型主流路线的重要原因。', follow: '面试时最好直接说“training-inference alignment”。'},
      { q: 'causal mask 到底在防什么？为什么不是可有可无的实现细节？', a: '它在防止当前位置看到未来 token。如果没有 mask，模型会在训练中借助未来信息降低损失，但这并不是推理时可用的信息，因此训练目标会失真。causal mask 是自回归语言建模成立的前提，不是可选优化。', follow: '不要只说“防止泄漏”，要进一步说明“训练目标失真”。'},
      { q: 'GPT 里的 decoder 和原始 Transformer decoder 有什么结构差别？', a: '原始 decoder 包含 masked self-attention、encoder-decoder cross-attention 和 FFN；GPT 类 decoder-only 模型通常只有 masked self-attention 与 FFN，因为它不依赖单独的 encoder 输出。', follow: '这题经常用来检查你是否把原始论文和后来的 GPT 混淆了。'},
      { q: '为什么 decoder-only 也能做分类、抽取、判断等“理解任务”？', a: '因为它本质上仍然学到了语言分布与上下文条件建模能力，只是训练主目标是生成。很多理解任务可以被改写成生成式形式，比如输出标签词、答案文本或结构化结果。但如果任务高度依赖高效双向表征，专门的 encoder 仍可能更合适。', follow: '回答不要极端化，说成 “decoder 不能理解” 或 “encoder 没用了” 都不对。'},
      { q: '为什么大模型推理常常比训练给用户的直观感受更慢？', a: '因为训练阶段可以并行处理整段序列，而推理阶段必须逐 token 输出，且每个 token 都会引入一次前向计算和采样决策。KV Cache 会降低单步成本，但不会改变“一个 token 一个 token 地生成”这一事实。', follow: '可以主动补充 throughput 和 latency 的区别。'},
      { q: 'KV Cache 的核心收益和核心代价分别是什么？', a: '收益是避免对历史 token 的 Key 和 Value 重复计算，从而降低每步生成成本；代价是显存占用会随着 batch、层数、头数和上下文长度增长，而且长上下文下 cache 管理本身也会成为系统瓶颈。', follow: '如果你只说“加速推理”，往往不够。'},
      { q: '为什么说 decoder-only 更容易做 in-context learning？', a: '因为它在预训练时就一直在学习“给定前缀继续写”，而 few-shot prompt 本质上就是把若干示例也塞进前缀，让模型在同一自回归机制里继续生成。模型规模增大后，这种前缀条件建模会涌现出较强的模式适配能力。', follow: '这是 GPT-3 面经里非常高频的一类题。'},
      { q: '如果让你比较 encoder-only 和 decoder-only 的预训练损失，你会怎么讲？', a: 'encoder-only 常见的是 MLM，只在被遮盖位置上计算损失；decoder-only 常见的是 CLM，对整条序列逐位置计算 next-token loss。前者更像表征学习，后者更像生成分布建模。', follow: '不要只说一个是 BERT，一个是 GPT，要把损失形式说出来。'},
      { q: '为什么 decoder-only 在超长文本下仍然很难？', a: '因为自注意力复杂度随上下文长度增长，KV Cache 占用也会膨胀，而且越长的上下文，历史信息越难被有效利用。即便通过位置编码改进和系统优化支持更长上下文，真正保持有效推理仍是难题。', follow: '这类问题常常会引到 RoPE、滑动窗口注意力和检索增强。'}
    ]
  },
  {
    id: 'moe',
    number: '4',
    title: 'MoE（专家混合模型）',
    conceptHtml: `
      <section class="card hero-card">
        <p>MoE 这一节绝不能只讲“参数更多、效果更强”。真正要讲的是：为什么它能放大总参数量却不让每个 token 的计算量线性增加；路由器到底做了什么；top-1 和 top-2 routing 有什么区别；为什么它的难点主要在通信、负载均衡、容量控制和系统实现，而不在公式本身。</p>
      </section>

      <article class="card section-card">
        <div class="kicker">概念速通</div>
        <h2>MoE（专家混合模型）</h2>
        <p>MoE 不是把整座 Transformer 彻底推翻，而是通常把其中参数最重的 <strong>FFN 子层</strong> 替换成多个专家网络，再由一个路由器为每个 token 选择少数几个专家参与计算。于是，模型的<strong>总参数量</strong>可以非常大，但单个 token 实际激活的只是其中一小部分参数。也就是说，MoE 扩的是容量，不是让每一步都把所有参数跑一遍。</p>

        <figure class="figure-card medium">
          <img src="assets/switch-moe-official.png" alt="Switch Transformer 官方图" />
          <figcaption><strong>官方图：</strong>Switch Transformer 路由示意。把这张图看懂，比背 “MoE=专家混合” 四个字重要得多。真正的流程是：<strong>token 表示先进入 router，router 输出各专家分数，再选 top-k 专家，最后按门控权重聚合专家输出</strong>。</figcaption>
        </figure>

        <p>设 token 表示为 \(h\)，路由器参数为 \(W_r\)。常见的门控打分可写为：</p>
        <div class="formula-card">
          <div class="formula-title">MoE 路由与聚合的标准形式</div>
          <div class="equation">\[
            g = \mathrm{softmax}(W_r h)
          \]</div>
          <div class="equation">\[
            y = \sum_{e \in \mathcal{S}(h)} \tilde{g}_e \, E_e(h)
          \]</div>
          <p>这里，\(g\) 是所有专家的门控分数，\(\mathcal{S}(h)\) 是为 token 选出的 top-k 专家集合，\(\tilde{g}_e\) 是归一化后的专家权重，\(E_e(h)\) 是第 \(e\) 个专家对输入 \(h\) 的输出。Switch Transformer 把 \(k\) 简化成 1，也就是每个 token 只去一个专家；Mixtral 常见的是 top-2 routing，即每个 token 同时去两个专家。</p>
        </div>

        <div class="code-card">
          <div class="code-head">
            <span class="code-lang">python</span>
            <button class="copy-btn" type="button" data-copy-target="code-moe">复制</button>
          </div>
          <pre><code id="code-moe">def moe_forward(h, router, experts, k=2):
    logits = router(h)                 # [num_experts]
    weights = softmax(logits)
    topk_idx = top_k(weights, k)
    topk_w = normalize(weights[topk_idx])

    out = 0
    for idx, w in zip(topk_idx, topk_w):
        out += w * experts[idx](h)
    return out</code></pre>
        </div>

        <p>但是，MoE 最大的价值和最大的问题，恰恰是同一个地方：<strong>稀疏激活</strong>。价值在于每个 token 只激活少量专家，因此在接近原有计算预算的情况下，能把模型总参数量做得更大；问题在于，token 会被路由到不同专家，这会带来复杂的跨设备通信、专家负载不均衡和容量溢出问题。如果回答 MoE 只说“参数量更大”，通常会被面试官追问到卡住。</p>

        <div class="table-card">
          <table>
            <thead>
              <tr>
                <th>概念</th>
                <th>真正含义</th>
                <th>面试时最容易答错的点</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>总参数量</td>
                <td>模型所有专家参数之和</td>
                <td>误以为每次前向都会全部参与计算</td>
              </tr>
              <tr>
                <td>激活参数量</td>
                <td>单个 token 实际使用到的参数</td>
                <td>常被忽略，导致不会解释 MoE 为何省算力</td>
              </tr>
              <tr>
                <td>路由器</td>
                <td>为 token 选择专家的门控模块</td>
                <td>只会说“打分”，不会解释 top-k 与容量控制</td>
              </tr>
              <tr>
                <td>负载均衡</td>
                <td>避免所有 token 挤向少数专家</td>
                <td>把它误认为只是实现细节，而非训练成败关键</td>
              </tr>
            </tbody>
          </table>
        </div>

        <p>MoE 的系统难点至少有四个。第一，<strong>负载不均衡</strong>：少数热门专家可能过载，冷门专家几乎不更新。第二，<strong>all-to-all 通信</strong>：多机多卡下，token 需要在专家之间分发与收集。第三，<strong>容量限制</strong>：每个专家单步能接多少 token 不是无限的，超过容量会丢 token 或走降级逻辑。第四，<strong>训练与推理复杂度</strong>：虽然单 token 计算不线性增长，但系统编排更复杂，延迟和稳定性都更难控制。</p>

        <div class="callout-card">
          <h3>MoE 不该怎么讲</h3>
          <p>最糟糕的讲法是“MoE 就是白送参数”。它不是白送。它是把密集计算换成路由稀疏计算，换来的不仅是更大的模型容量，也是一整套更复杂的系统工程问题。面试里只要你能主动把“专家路由、负载均衡、通信开销、capacity overflow”这些词说出来，通常就已经明显高于只会复述概念的人。</p>
        </div>

        <div class="link-pills">
          <a href="https://arxiv.org/abs/2101.03961" target="_blank" rel="noreferrer">Switch Transformer 论文</a>
          <a href="https://arxiv.org/abs/2401.04088" target="_blank" rel="noreferrer">Mixtral 论文</a>
        </div>
      </article>
    `,
    interview: [
      { q: '为什么 MoE 能在每个 token 计算量不显著增加的情况下扩大模型容量？', a: '因为 MoE 扩的是总参数量，而不是让每个 token 使用全部参数。每个 token 只被路由到少数几个专家，所以单步计算量更接近“激活参数量”，而不是“总参数量”。这就是它能在相近 FLOPs 下提高容量的根本原因。', follow: '回答时一定要把总参数和激活参数区分开。'},
      { q: 'MoE 的 router 到底做了什么？', a: 'router 根据 token 表示输出各专家分数，再从中选出 top-k 专家，并给这些专家分配归一化权重。它不是一个装饰模块，而是决定 token 走向哪部分参数空间的关键。', follow: '如果只说“router 打分”，通常不够。最好补上 top-k 和权重聚合。'},
      { q: 'Switch Transformer 为什么是 top-1，而 Mixtral 常说 top-2？', a: 'top-1 routing 让实现更简单、通信更少，但表达能力可能受限；top-2 routing 让一个 token 同时经过两个专家，通常更稳健、更有表达力，但系统复杂度和通信成本也更高。', follow: '回答时可以顺手说明这不是“谁先进”，而是 trade-off。'},
      { q: 'MoE 的主要难点是什么？', a: '重点不是公式，而是工程：专家负载不均衡、all-to-all 通信开销、capacity overflow、训练不稳定、推理部署复杂。这题最忌讳回答成“训练有点难”。一定要把难点拆开说。', follow: '这是 MoE 面经里最常出现的追问。'},
      { q: '为什么要做负载均衡损失？', a: '因为如果所有 token 都偏向少数热门专家，这些专家会过载，其他专家学不到东西，MoE 的容量优势就失去了。负载均衡损失的目标是让 token 路由在专家之间更均匀，提高专家利用率和训练稳定性。', follow: '可以补充：这既影响收敛，也影响吞吐。'},
      { q: '什么是 capacity overflow？为什么它很麻烦？', a: '每个专家在单步里通常有容量上限，如果一个 batch 中被路由到该专家的 token 太多，超出的 token 可能被丢弃、回退或延迟处理。这会影响训练稳定性、有效 batch 分配以及推理时的延迟一致性。', follow: '很多人讲 MoE 时会完全漏掉这个点。'},
      { q: 'MoE 适合什么类型的模型扩展思路？', a: '它适合在不希望每步 FLOPs 随总参数线性增长的前提下继续扩模型容量。尤其在 dense 模型继续做大成本过高时，稀疏激活是很有吸引力的一条路线。', follow: '但别忘了补一句：系统复杂度也随之上升。'},
      { q: 'Mixtral 还是 decoder-only 吗？为什么？', a: '是。因为它的主干仍然是自回归 decoder-only 语言模型，只是把其中的 FFN 改成了稀疏专家层。也就是说，预训练和生成范式没变，变的是每层的参数激活方式。', follow: '这题常用来测你是否能区分“主干架构”和“层内子模块变化”。'},
      { q: 'MoE 是否一定比 dense 模型更快？', a: '不一定。理论上单 token 激活参数更少，但实际系统里路由、通信、负载不均衡和部署开销都可能把收益吃掉。面试时最好直接说：MoE 是“更大容量 / 更复杂系统”的交换，不是无条件更快。', follow: '这句答出来，通常就比较成熟了。'}
    ]
  },
  {
    id: 'model-families',
    number: '5',
    title: '不同大模型的预训练架构',
    conceptHtml: `
      <section class="card hero-card">
        <p>这一节不适合一段段孤立地讲模型名字，而更适合放在同一张坐标系里比较。用户点进来后，应该能快速回答：BERT、T5、GPT、Llama、BLOOM、Mixtral 到底分别属于哪条架构路线；它们的预训练目标有什么不同；为什么这些选择与下游能力、工程成本和时代背景一致。</p>
      </section>

      <article class="card section-card">
        <div class="kicker">概念速通</div>
        <h2>不同大模型的预训练架构</h2>
        <p>讲不同大模型路线时，最忌讳的方式是把模型名字堆成购物清单。更好的方法是先定四个比较轴：<strong>主干架构、预训练目标、信息流方向、典型能力</strong>。有了这四个轴，BERT、T5、GPT、LLaMA、BLOOM、Mixtral 的差别就会变得很清楚。</p>

        <div class="figure-grid-3">
          <figure class="figure-card small">
            <img src="assets/bert_page_14.png" alt="BERT 论文图" />
            <figcaption><strong>BERT 路线：</strong>encoder-only，双向上下文，核心在表示学习。</figcaption>
          </figure>
          <figure class="figure-card small">
            <img src="assets/transformer-overview-official.png" alt="Transformer 总图" />
            <figcaption><strong>T5 / 原始 Transformer 路线：</strong>encoder-decoder，输入输出显式分离，适合 text-to-text。</figcaption>
          </figure>
          <figure class="figure-card small">
            <img src="assets/switch-moe-official.png" alt="MoE 图" />
            <figcaption><strong>Mixtral 路线：</strong>decoder-only 主干上加入稀疏 MoE 扩展容量。</figcaption>
          </figure>
        </div>

        <div class="table-card">
          <table>
            <thead>
              <tr>
                <th>模型</th>
                <th>架构</th>
                <th>预训练目标</th>
                <th>一句话理解</th>
                <th>面试时必须点出的重点</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>BERT</td>
                <td>Encoder-only</td>
                <td>MLM（原版含 NSP）</td>
                <td>双向表示学习代表</td>
                <td>擅长理解，不天然适合开放式生成</td>
              </tr>
              <tr>
                <td>T5</td>
                <td>Encoder-Decoder</td>
                <td>Span corruption / text-to-text</td>
                <td>把各种任务统一改写成文本输入输出</td>
                <td>任务统一性强，条件生成自然</td>
              </tr>
              <tr>
                <td>GPT-3</td>
                <td>Decoder-only</td>
                <td>CLM</td>
                <td>开放式生成与 in-context learning 代表</td>
                <td>训练和推理一致，自回归是核心</td>
              </tr>
              <tr>
                <td>Llama 2</td>
                <td>Decoder-only</td>
                <td>CLM</td>
                <td>高效开放权重基础模型路线</td>
                <td>更优的数据和训练配方同样重要</td>
              </tr>
              <tr>
                <td>BLOOM</td>
                <td>Decoder-only</td>
                <td>CLM</td>
                <td>多语言开放模型路线</td>
                <td>decoder-only 也能支持强多语言预训练</td>
              </tr>
              <tr>
                <td>Mixtral</td>
                <td>Decoder-only + MoE</td>
                <td>CLM</td>
                <td>在生成主干上做稀疏专家扩展</td>
                <td>总参数与激活参数要分清楚</td>
              </tr>
            </tbody>
          </table>
        </div>

        <p>如果一定要把这些路线浓缩成一句面试里最实用的话，那就是：<strong>不是谁“更先进”，而是谁与目标任务、训练预算、推理方式更匹配。</strong> BERT 的双向表示让它在理解和检索上很强；T5 把任务统一成 text-to-text，因此很适合摘要、翻译、问答等条件生成；GPT 和 LLaMA 走 decoder-only，是因为开放式生成是通用大模型最核心的使用形态；Mixtral 继续沿用 decoder-only 主干，但在 FFN 上换成 MoE，让容量继续放大。</p>

        <div class="callout-card">
          <h3>这节真正要会的不是模型名字，而是比较方法</h3>
          <p>面试官往往不是想听你背“BERT 是 2018 年的、GPT-3 是 2020 年的”。他更想看你能不能把新模型迅速放到一个分析框架里：主干架构是什么？信息流怎么走？训练目标是什么？主要想优化哪类能力？工程代价和推理代价是什么？只要这个框架在，你换成 Llama 3、Mistral、Qwen，思路也是一样的。</p>
        </div>

        <div class="link-pills">
          <a href="https://arxiv.org/abs/1810.04805" target="_blank" rel="noreferrer">BERT</a>
          <a href="https://arxiv.org/abs/1910.10683" target="_blank" rel="noreferrer">T5</a>
          <a href="https://arxiv.org/abs/2005.14165" target="_blank" rel="noreferrer">GPT-3</a>
          <a href="https://arxiv.org/abs/2307.09288" target="_blank" rel="noreferrer">Llama 2</a>
          <a href="https://arxiv.org/abs/2211.05100" target="_blank" rel="noreferrer">BLOOM</a>
          <a href="https://arxiv.org/abs/2401.04088" target="_blank" rel="noreferrer">Mixtral</a>
        </div>
      </article>
    `,
    interview: [
      { q: 'BERT、T5、GPT 三条预训练路线最本质的差异是什么？', a: '最本质的差异是信息流方向和预训练目标。BERT 是双向编码的 MLM；T5 是 encoder-decoder 的 text-to-text 去噪；GPT 是单向自回归 CLM。对应地，三者分别更偏向理解、条件生成和开放式生成。', follow: '答题时最好把“架构—目标—能力”三连起来说。'},
      { q: '为什么 GPT 路线后来压过了 encoder-decoder，成为通用大模型主流？', a: '因为通用大模型最核心的使用形态是开放式生成，而 decoder-only 的训练目标和推理方式最一致，规模扩展也更自然。encoder-decoder 并没有失去价值，只是在统一通用生成底座这件事上没有 decoder-only 那么直接。', follow: '不要答成“因为 GPT 更先进”，这种说法太空。'},
      { q: '为什么 BERT 仍然没有“过时”？', a: '因为很多任务并不是开放式生成，而是高质量表征学习、检索、重排序、分类、抽取。在这些场景里，encoder-only 仍然非常有竞争力。判断架构不能只看聊天能力。', follow: '这类题常出现在做搜索、推荐、检索岗位时。'},
      { q: 'T5 的优势到底是什么？', a: '它把各种任务统一改写成 text-to-text，这让训练与任务接口更统一，也让模型天然适配摘要、翻译、问答、改写等条件生成任务。它不是“介于 BERT 和 GPT 中间”，而是另一条清晰的任务统一路线。', follow: '很多人会把 T5 讲成过渡产物，这不够准确。'},
      { q: 'Llama 2 和 GPT-3 同样都是 decoder-only，为什么还要单独拿出来说？', a: '因为主干架构相同不意味着训练配方、数据治理、开源策略和工程优化相同。Llama 2 代表的是更高效、更开放的基础模型路线。面试里如果只会按“架构名字”比较，会显得太浅。', follow: '这题常用来测试你是否只会背结构，不会谈训练体系。'},
      { q: 'BLOOM 这种多语言模型为什么仍然选择 decoder-only？', a: '因为 decoder-only 的自回归语言建模并不局限于单语言。只要数据和 tokenizer 设计得当，它同样可以扩展到多语言场景。BLOOM 的意义之一就是说明开放权重、多语言和 decoder-only 可以结合。', follow: '如果再被追问，多说一句 tokenizer 和语料分布。'},
      { q: '为什么 Mixtral 不能简单理解成“更大的 GPT”？', a: '因为它不是单纯把 dense 参数做大，而是在 decoder-only 主干中引入了稀疏 MoE。总参数量更大，但单 token 激活参数不同，系统代价也不同。', follow: '面试时一定要主动点出“总参数 vs 激活参数”。'},
      { q: '如果让你选一个企业内部基础模型路线，你怎么选？', a: '如果目标是通用问答、写作、Agent、代码生成，我会优先考虑 decoder-only；如果目标是强检索和高质量表示学习，encoder 可能更合适；如果主要做条件生成，比如摘要和翻译，encoder-decoder 也非常合理。选型不应先看流行度，而应先看任务形态和推理约束。', follow: '这题考的是架构判断能力，不是背论文。'},
      { q: '如何回答“为什么现在很少有人再大规模新训 encoder-only 基础模型”？', a: '可以说，并不是没人做，而是资金、算力和通用生成需求推动了 decoder-only 成为更显眼的主流。另一方面，很多 encoder 价值仍在持续释放，比如 embedding、reranker、检索和多模态对齐。', follow: '这题容易被答成极端结论。'},
      { q: '如果面试官让你对一个新模型做架构归类，你会怎么切入？', a: '我会先看它的输入输出形式、注意力可见性、训练目标、是否需要 cross-attention、是否稀疏激活，然后再看它主要优化的是理解、条件生成还是开放式生成能力。先看分析框架，再看名字。', follow: '这个回答方式本身就能体现你的结构化思维。'}
    ]
  }
];

let currentSectionId = sections[0].id;
let currentMode = 'concept';
let qaExpandAll = false;

const nav = document.getElementById('sectionNav');
const searchInput = document.getElementById('searchInput');
const pageTitle = document.getElementById('pageTitle');
const contentHost = document.getElementById('contentHost');
const conceptBtn = document.getElementById('conceptBtn');
const interviewBtn = document.getElementById('interviewBtn');
const qaExpandBtn = document.getElementById('qaExpandBtn');

function renderNav(keyword = '') {
  const key = keyword.trim().toLowerCase();
  nav.innerHTML = '';
  sections
    .filter(section => !key || section.title.toLowerCase().includes(key) || section.conceptHtml.toLowerCase().includes(key) || section.interview.some(item => item.q.toLowerCase().includes(key) || item.a.toLowerCase().includes(key)))
    .forEach(section => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'nav-item' + (section.id === currentSectionId ? ' active' : '');
      btn.innerHTML = `<span class="nav-num">${section.number}</span>${section.title}`;
      btn.addEventListener('click', () => {
        currentSectionId = section.id;
        renderNav(searchInput.value);
        renderContent();
      });
      nav.appendChild(btn);
    });
}

function renderInterview(section) {
  const toolbar = `
    <section class="card hero-card">
      <p>这一栏按面试使用场景写。你可以保留折叠模式逐题练，也可以切到“全览模式”一次把题目和参考回答全部亮出来。这里的问题不再只放几道泛题，而是尽量往真实面试里那种细追问靠近。</p>
    </section>
    <div class="qa-tools">
      <p>当前共 ${section.interview.length} 道高频追问。默认折叠，适合自测；切到“全览模式”后，会直接展开全部题目与答案。</p>
      <span class="footer-tip">模式切换只影响当前小节</span>
    </div>
  `;
  const items = section.interview.map((item, idx) => `
    <details class="qa-item ${qaExpandAll ? 'full' : ''}" ${qaExpandAll ? 'open' : ''}>
      <summary>${idx + 1}. ${item.q}</summary>
      <div class="qa-answer">
        <h4>参考回答</h4>
        <p>${item.a}</p>
        <h4>追问提示</h4>
        <p class="mini">${item.follow}</p>
      </div>
    </details>
  `).join('');
  return toolbar + `<div class="qa-list">${items}</div>`;
}

function enhanceCodeCopy() {
  document.querySelectorAll('.copy-btn').forEach(btn => {
    btn.addEventListener('click', async () => {
      const targetId = btn.getAttribute('data-copy-target');
      const node = document.getElementById(targetId);
      if (!node) return;
      try {
        await navigator.clipboard.writeText(node.innerText);
        const old = btn.textContent;
        btn.textContent = '已复制';
        btn.classList.add('done');
        setTimeout(() => {
          btn.textContent = old;
          btn.classList.remove('done');
        }, 1200);
      } catch (e) {
        btn.textContent = '复制失败';
        setTimeout(() => btn.textContent = '复制', 1200);
      }
    }, { once: false });
  });
}

function renderContent() {
  const section = sections.find(item => item.id === currentSectionId);
  if (!section) return;
  pageTitle.textContent = section.title;
  if (currentMode === 'concept') {
    qaExpandBtn.classList.add('hidden');
    contentHost.innerHTML = section.conceptHtml;
  } else {
    qaExpandBtn.classList.remove('hidden');
    qaExpandBtn.textContent = qaExpandAll ? '折叠模式' : '全览模式';
    contentHost.innerHTML = renderInterview(section);
  }
  enhanceCodeCopy();
  if (window.MathJax?.typesetPromise) {
    window.MathJax.typesetPromise([contentHost]).catch(() => {});
  }
}

conceptBtn.addEventListener('click', () => {
  currentMode = 'concept';
  conceptBtn.classList.add('active');
  interviewBtn.classList.remove('active');
  renderContent();
});

interviewBtn.addEventListener('click', () => {
  currentMode = 'interview';
  interviewBtn.classList.add('active');
  conceptBtn.classList.remove('active');
  renderContent();
});

qaExpandBtn.addEventListener('click', () => {
  qaExpandAll = !qaExpandAll;
  if (currentMode === 'interview') renderContent();
});

searchInput.addEventListener('input', () => renderNav(searchInput.value));

renderNav();
renderContent();
