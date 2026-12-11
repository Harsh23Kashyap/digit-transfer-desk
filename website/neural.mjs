export const NFES=[1,2,4,8,16,32,64,128];
export function compileModel(saved){
 const sizes=saved.conditioned?[75,128,128,64]:[65,128,128,64];
 if(!Array.isArray(saved.layers)||saved.layers.length!==3)throw new Error('Invalid model layers.');
 const layers=saved.layers.map((row,i)=>{if(row.input!==sizes[i]||row.output!==sizes[i+1]||row.weights.length!==row.input*row.output||row.bias.length!==row.output)throw new Error('Model dimensions do not match.');if(!row.weights.every(Number.isFinite)||!row.bias.every(Number.isFinite))throw new Error('Nonfinite model value.');return {...row,weights:Float64Array.from(row.weights),bias:Float64Array.from(row.bias)};});
 return {arm:saved.arm,seed:saved.seed,conditioned:saved.conditioned,layers};
}
export function velocity(model,input,time,label){
 let x=new Float64Array(model.conditioned?75:65);x.set(input);x[64]=time;
 if(model.conditioned){if(!Number.isInteger(label)||label<0||label>9)throw new Error('This model requires a supplied digit label.');x[65+label]=1;}
 for(let layer=0;layer<3;layer++){const row=model.layers[layer],next=new Float64Array(row.output);for(let i=0;i<row.output;i++){let sum=row.bias[i],base=i*row.input;for(let j=0;j<row.input;j++)sum+=row.weights[base+j]*x[j];next[i]=layer<2?Math.max(0,sum):sum;}x=next;}
 return x;
}
export function flow(model,input,nfe,label){
 if(input.length!==64||![...input].every(Number.isFinite)||!NFES.includes(nfe))throw new Error('Use 64 finite pixels and a saved query budget.');
 let x=Float64Array.from(input);for(let k=0;k<nfe;k++){const v=velocity(model,x,k/nfe,label);for(let i=0;i<64;i++)x[i]+=v[i]/nfe;}
 if(![...x].every(Number.isFinite))throw new Error('The local output is not finite.');return x;
}
export function rotateClockwise(pixels){const result=new Float64Array(64);for(let r=0;r<8;r++)for(let c=0;c<8;c++)result[r*8+c]=pixels[(7-c)*8+r];return result;}
export function classify(pixels,classifier){let best=-Infinity,label=null;for(let k=0;k<10;k++){let score=classifier.intercept[k];for(let i=0;i<64;i++)score+=pixels[i]*classifier.coef[k][i];if(score>best){best=score;label=classifier.classes[k];}}return label;}
