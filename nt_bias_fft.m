function [c0,c1]=nt_bias_fft(x,freq,nfft)
%[c0,c1]=nt_bias_fft(x,freq,nfft) - covariance with and w/o filter bias
%
% x: data 
% freq: row vector of normalized frequencies to keep (wrt sr)
% nfft: fft size
%
% The filter has zeros at all frequencies except those immediately inferior
% or superior to values in vector freq.
% 
% If freq has two rows, keep frequencies between corresponding values on
% first and second row.
%
% NoiseTools

if max(freq(:))>0.5; error('frequencies should be <= 0.5'); end
if nfft>size(x,1); error('nfft too large'); end

filt=zeros(nfft/2+1,1);

if size(freq,1)==1
    for k=1:size(freq,2)
        idxFloat=freq(1,k)*nfft+1; % fractional bin location
        idxFloat=max(1,min(idxFloat,nfft/2+1));
        idx0=floor(idxFloat);
        idx1=min(idx0+1,nfft/2+1);
        w=idxFloat-idx0; % linear weight toward upper bin
        filt(idx0)=filt(idx0)+(1-w);
        if idx1~=idx0
            filt(idx1)=filt(idx1)+w;
        end
    end
elseif size(freq,1)==2
    for k=1:size(freq,2)
        startFloat=freq(1,k)*nfft+1;
        endFloat=freq(2,k)*nfft+1;
        startFloat=max(1,min(startFloat,nfft/2+1));
        endFloat=max(1,min(endFloat,nfft/2+1));
        idxStart=floor(startFloat);
        idxEnd=ceil(endFloat);
        idxStart=max(idxStart,1); idxEnd=max(idxEnd,idxStart);
        filt(idxStart:idxEnd)=1;
        % soften edges if fractional
        if idxStart<=nfft/2+1
            filt(idxStart)=max(filt(idxStart),1-(startFloat-idxStart));
        end
        if idxEnd<=nfft/2+1
            filt(idxEnd)=max(filt(idxEnd),endFloat-idxEnd+1);
        end
    end
else
    error('freq should have one or two rows');
end

filt=[filt;flipud(filt(2:end-1))];

%plot(filt); pause

w=hanning(nfft);

%plot(filt); return

[m,n,o]=size(x);
c0=nt_cov(x);
c1=zeros(size(c0));
for j=1:o
    nframes=ceil((m-nfft/2)/(nfft/2));
    for k=1:nframes
        idx=(k-1)*nfft/2;
        idx=min(idx,m-nfft);
        z=x(idx+1:idx+nfft,:,j);
        Z=fft(nt_vecmult(z,w));
        Z=nt_vecmult(Z,filt);
        c1=c1+real(Z'*Z);
    end
end

%[todss,fromdss,ratio,pwr]=dss0(c0,c1);     
