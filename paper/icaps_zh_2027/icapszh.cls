% Independent Chinese reading layout. The official AAAI 2027 style is not modified.
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{icapszh}[2026/12/13 Chinese working manuscript for ICAPS]
\LoadClass[letterpaper,twocolumn,10pt]{article}
\RequirePackage{iftex}
\RequireXeTeX
\RequirePackage{xeCJK}
\setmainfont{Times New Roman}
\setsansfont{Arial}
\setmonofont{Courier New}
\IfFontExistsTF{SimSun}{
  \setCJKmainfont{SimSun}[BoldFont=SimHei,ItalicFont=KaiTi]
  \setCJKsansfont{SimHei}
}{
  \setCJKmainfont{FandolSong-Regular}[BoldFont=FandolHei-Regular,ItalicFont=FandolKai-Regular]
  \setCJKsansfont{FandolHei-Regular}
}
\RequirePackage{graphicx,booktabs,amsmath,amssymb}
\RequirePackage[hyphens]{url}
\RequirePackage{natbib}
\RequirePackage{caption,placeins}
\setcitestyle{authoryear,round,aysep={},citesep={;}}
\urlstyle{rm}
\setlength{\bibhang}{0pt}
\setlength{\bibsep}{3pt plus 1pt}
\setlength{\textheight}{9in}
\setlength{\textwidth}{7in}
\setlength{\columnsep}{0.375in}
\setlength{\topmargin}{-0.25in}
\setlength{\oddsidemargin}{-0.25in}
\setlength{\evensidemargin}{-0.25in}
\setlength{\headheight}{0pt}
\setlength{\headsep}{0pt}
\setlength{\parindent}{1em}
\renewcommand\normalsize{\@setfontsize\normalsize{10pt}{11pt}%
 \abovedisplayskip 7pt plus 2pt minus 2pt\belowdisplayskip \abovedisplayskip
 \abovedisplayshortskip 3pt plus 1pt\belowdisplayshortskip 5pt plus 2pt}
\renewcommand\small{\@setfontsize\small{9pt}{10pt}}
\renewcommand\large{\@setfontsize\large{11pt}{12pt}}
\renewcommand\Large{\@setfontsize\Large{12pt}{14pt}}
\renewcommand\LARGE{\@setfontsize\LARGE{14pt}{16pt}}
\normalsize
\pagestyle{empty}
\frenchspacing
\flushbottom
\setcounter{secnumdepth}{2}
\renewcommand\figurename{图}
\renewcommand\tablename{表}
\renewcommand\refname{参考文献}
\renewcommand\section{\@startsection{section}{1}{\z@}{-2ex plus -.5ex minus -.2ex}{3pt plus 2pt minus 1pt}{\centering\Large\bfseries}}
\renewcommand\subsection{\@startsection{subsection}{2}{\z@}{-2ex plus -.5ex minus -.2ex}{3pt plus 2pt minus 1pt}{\large\bfseries\raggedright}}
\renewcommand{\maketitle}{\twocolumn[{\vbox to 2.25in{\hsize\textwidth\centering\vfil
 {\LARGE\bfseries \@title\par}\vskip 14pt
 {\Large\bfseries \@author\par}\vfil}}]\thispagestyle{empty}}
\renewenvironment{abstract}{\centerline{\bfseries 摘要}\setlength{\leftmargini}{10pt}\begin{quote}\small}{\par\end{quote}}
\DeclareCaptionLabelSeparator{zhsep}{\quad}
\captionsetup{font=normalsize,labelsep=zhsep}
\AtBeginDocument{\special{papersize=8.5in,11in}}
\endinput
